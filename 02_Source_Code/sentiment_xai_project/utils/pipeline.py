"""统一门面流水线（Facade 模式）：串联模型管理、全层追踪、多态归因与可视化。

CLI（main.py）、Streamlit（streamlit_app.py）与 Flask 网页版（web_app.py）
全部复用同一个 SentimentXAIPipeline，彻底消除三端重复的数据拼装与归因逻辑。
"""

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from utils.attention_trace import AttentionTracer
from utils.explain import (
    AttentionRolloutAttributor,
    BaseAttributor,
    FaithfulnessEvaluator,
    GradientInputAttributor,
    LastLayerAttributor,
    OcclusionAttributor,
    align_subwords,
)
from utils.model_loader import DEFAULT_MODEL_NAME, SentimentModelManager
from utils.schemas import AnalysisResult, AttributionResult, CounterfactualResult
from utils.visualizer import AttentionVisualizer


def _round_list(arr, nd: int = 3):
    return np.round(np.asarray(arr, dtype=np.float64), nd).tolist()


class SentimentXAIPipeline:
    """情感分析与注意力可解释性统一分析引擎。"""

    def __init__(
        self,
        model_manager: Optional[SentimentModelManager] = None,
        attributors: Optional[Sequence[BaseAttributor]] = None,
        visualizer: Optional[AttentionVisualizer] = None,
        max_tokens: Optional[int] = None,
        evaluate_faithfulness: bool = True,
    ) -> None:
        self.model_manager = model_manager or SentimentModelManager(DEFAULT_MODEL_NAME)
        self.attributors: List[BaseAttributor] = (
            list(attributors)
            if attributors is not None
            else [
                LastLayerAttributor(),
                AttentionRolloutAttributor(),
                OcclusionAttributor(),
                GradientInputAttributor(),
            ]
        )
        self.visualizer = visualizer or AttentionVisualizer()
        self.max_tokens = max_tokens
        self.evaluate_faithfulness = evaluate_faithfulness
        self._tracer: Optional[AttentionTracer] = None

    def ensure_ready(self) -> AttentionTracer:
        """懒加载模型与追踪器，进程内复用。"""
        model, tokenizer = self.model_manager.load()
        if (
            self._tracer is None
            or self._tracer.model is not model
            or self._tracer.tokenizer is not tokenizer
        ):
            self._tracer = AttentionTracer(
                model, tokenizer, max_tokens=self.max_tokens
            )
        return self._tracer

    def analyze(
        self,
        text: str,
        max_tokens: Optional[int] = None,
    ) -> AnalysisResult:
        """执行完整分析：单次前向 6 层追踪 + 多策略归因 + 忠实度评估。"""
        t0 = time.perf_counter()
        tracer = self.ensure_ready()
        model, tokenizer = tracer.model, tracer.tokenizer

        eff_max = max_tokens if max_tokens is not None else self.max_tokens
        trace = tracer.trace(text, max_tokens=eff_max)

        words, word_spans = align_subwords(trace.tokens)
        attributions: Dict[str, AttributionResult] = {}
        for attr in self.attributors:
            attributions[attr.key] = attr.explain(
                trace=trace,
                words=words,
                word_spans=word_spans,
                model=model,
                tokenizer=tokenizer,
            )

        if self.evaluate_faithfulness and words:
            FaithfulnessEvaluator.evaluate(
                trace=trace,
                word_spans=word_spans,
                attributions=attributions,
                model=model,
                tokenizer=tokenizer,
            )

        last_weights = trace.last_layer.weights[0].cpu().numpy()
        head_idx, head_top = AttentionTracer.pick_peaked_head(last_weights)

        elapsed = round(time.perf_counter() - t0, 3)
        return AnalysisResult(
            trace=trace,
            words=words,
            word_spans=word_spans,
            attributions=attributions,
            example_head=int(head_idx),
            head_top_idx=int(head_top),
            elapsed_seconds=elapsed,
        )

    @torch.no_grad()
    def evaluate_counterfactual(
        self,
        text: str,
        masked_word_indices: Sequence[int],
        max_tokens: Optional[int] = None,
    ) -> CounterfactualResult:
        """交互式反事实评估：将用户选中的任意词组替换为 [MASK]，单次前向对比预测变化。"""
        t0 = time.perf_counter()
        tracer = self.ensure_ready()
        model, tokenizer = tracer.model, tracer.tokenizer
        eff_max = max_tokens if max_tokens is not None else self.max_tokens
        inputs = tracer.validate_and_tokenize(text, max_tokens=eff_max)

        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        words, word_spans = align_subwords(tokens)
        n_words = len(words)

        clean_indices: List[int] = []
        seen = set()
        for raw_idx in masked_word_indices:
            if not isinstance(raw_idx, int) or isinstance(raw_idx, bool):
                raise ValueError("masked_indices 必须为整数列表。")
            if raw_idx < 0 or raw_idx >= n_words:
                raise ValueError(f"词下标 {raw_idx} 越界（有效范围 0 ~ {n_words - 1}）。")
            if raw_idx not in seen:
                seen.add(raw_idx)
                clean_indices.append(raw_idx)
        clean_indices.sort()

        mask_id = getattr(tokenizer, "mask_token_id", None)
        if mask_id is None:
            mask_id = getattr(tokenizer, "unk_token_id", 100)

        base_ids = inputs["input_ids"][0]
        base_mask = inputs["attention_mask"][0]
        cf_ids = base_ids.clone()
        for wi in clean_indices:
            s, e = word_spans[wi]
            cf_ids[s:e] = int(mask_id)

        batch_ids = torch.stack([base_ids, cf_ids], dim=0)
        batch_mask = torch.stack([base_mask, base_mask], dim=0)
        out = model(
            input_ids=batch_ids,
            attention_mask=batch_mask,
            output_attentions=False,
            output_hidden_states=False,
        )
        probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
        orig_probs = probs[0].tolist()
        new_probs = probs[1].tolist()

        cfg = model.config
        labels = [cfg.id2label[i] for i in sorted(cfg.id2label)]
        orig_idx = int(np.argmax(probs[0]))
        new_idx = int(np.argmax(probs[1]))
        orig_conf = float(probs[0, orig_idx])
        orig_prob_after = float(probs[1, orig_idx])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return CounterfactualResult(
            text=text,
            words=words,
            masked_indices=clean_indices,
            masked_words=[words[i] for i in clean_indices],
            orig_label=cfg.id2label[orig_idx],
            orig_confidence=orig_conf,
            orig_probs=orig_probs,
            new_label=cfg.id2label[new_idx],
            new_confidence=float(probs[1, new_idx]),
            new_probs=new_probs,
            labels=labels,
            orig_class_prob_after=orig_prob_after,
            confidence_drop=orig_conf - orig_prob_after,
            flipped=(orig_idx != new_idx),
            elapsed_ms=elapsed_ms,
        )

    @staticmethod
    def word_importance_score_dict(result: AnalysisResult) -> Dict[str, np.ndarray]:
        """构建传给 AttentionVisualizer.plot_word_importance 的统一方法字典。"""
        n_layers = result.trace.n_layers
        score_map: Dict[str, np.ndarray] = {}
        if "last_layer" in result.attributions:
            score_map[f"A：最后一层 L{n_layers - 1}"] = result.attributions[
                "last_layer"
            ].scores
        if "rollout" in result.attributions:
            score_map["B：attention rollout"] = result.attributions["rollout"].scores
        if "occlusion" in result.attributions:
            score_map["C：因果遮蔽 (Occlusion)"] = result.attributions[
                "occlusion"
            ].scores
        if "grad_input" in result.attributions:
            score_map["D：梯度×输入 (Grad×Input)"] = result.attributions[
                "grad_input"
            ].scores
        for key, attr in result.attributions.items():
            if key not in ("last_layer", "rollout", "occlusion", "grad_input"):
                score_map[attr.name] = attr.scores
        return score_map

    def build_web_payload(
        self,
        result: AnalysisResult,
        analysis_id: str,
    ) -> Dict[str, object]:
        """将 AnalysisResult 序列化为 Web 前端 /api/analyze 所需的 JSON 字典。"""
        tr = result.trace
        last = tr.last_layer
        focus_idx = tr.focus_token_idx

        dot: List[List[float]] = []
        ctx_norm: List[List[float]] = []
        layers_payload: List[Dict[str, object]] = []

        for l_idx in range(tr.n_layers):
            lt = tr.get_layer(l_idx)
            qh = lt.qh[0]
            kh = lt.kh[0]
            ctx = lt.ctx[0]
            dot.append(_round_list((qh[:, 0, :] * kh[:, focus_idx, :]).sum(-1).cpu().numpy(), 3))
            ctx_norm.append(_round_list(torch.linalg.norm(ctx[:, 0, :], dim=-1).cpu().numpy(), 3))

            raw_l = lt.raw_scores[0].cpu().numpy()
            sc_l = lt.scores[0].cpu().numpy()
            wt_l = lt.weights[0].cpu().numpy()
            layers_payload.append(
                {
                    "l": l_idx,
                    "scores": _round_list(sc_l, 2),
                    "weights": _round_list(wt_l, 4),
                    "entropy": _round_list(AttentionTracer.compute_head_entropy(wt_l), 3),
                    "raw_min": round(float(raw_l.min()), 2),
                    "raw_max": round(float(raw_l.max()), 2),
                    "scaled_min": round(float(sc_l.min()), 2),
                    "scaled_max": round(float(sc_l.max()), 2),
                    "cls_raw_std": _round_list(raw_l[:, 0, :].std(axis=-1), 3),
                    "cls_scaled_std": _round_list(sc_l[:, 0, :].std(axis=-1), 3),
                    "metrics": lt.metrics.to_dict(),
                }
            )

        h0 = tr.h0[0]
        norms = torch.linalg.norm(h0.float(), dim=-1).cpu().numpy()

        occ = result.occlusion_attr
        grad = result.grad_input_attr
        faithfulness = {}
        for key, attr in result.attributions.items():
            faithfulness[key] = {
                "name": attr.name,
                "comprehensiveness": (
                    round(float(attr.comprehensiveness), 4)
                    if attr.comprehensiveness is not None
                    else None
                ),
                "sufficiency": (
                    round(float(attr.sufficiency), 4)
                    if attr.sufficiency is not None
                    else None
                ),
                "top_k_words": list(attr.top_k_words),
            }

        return {
            "id": analysis_id,
            "text": tr.text,
            "tokens": tr.tokens,
            "t": tr.seq_len,
            "n_layers": tr.n_layers,
            "n_heads": tr.n_heads,
            "head_dim": tr.head_dim,
            "dim": tr.dim,
            "focus": {"idx": focus_idx, "token": tr.focus_token},
            "example_head": result.example_head,
            "head_top_token": tr.tokens[result.head_top_idx],
            "pred": {
                "label": tr.pred_label,
                "confidence": round(float(tr.confidence), 4),
                "labels": tr.labels,
                "probs": _round_list(tr.probs, 4),
            },
            "metrics": last.metrics.to_dict(),
            "shapes": {
                "h0": [1, tr.seq_len, tr.dim],
                "q": list(last.q.shape),
                "qh": list(last.qh.shape),
                "scores": list(last.scores.shape),
                "ctx": list(last.ctx.shape),
                "ctx_cat": list(last.ctx_cat.shape),
                "attn_out": list(last.attn_out.shape),
                "sa_out": list(last.sa_out.shape),
            },
            "embed": {
                "norms": _round_list(norms, 2),
                "pos_rows": tr.pos_rows,
            },
            "dot": dot,
            "ctx_norm": ctx_norm,
            "layers": layers_payload,
            "words": result.words,
            "s_last": _round_list(result.last_layer_attr.scores, 3),
            "s_roll": _round_list(result.rollout_attr.scores, 3),
            "s_occ": _round_list(occ.scores, 3) if occ is not None else [],
            "s_occ_delta": (
                _round_list(occ.raw_scores, 4)
                if (occ is not None and occ.raw_scores is not None)
                else []
            ),
            "s_grad": _round_list(grad.scores, 3) if grad is not None else [],
            "s_grad_raw": (
                _round_list(grad.raw_scores, 3)
                if (grad is not None and grad.raw_scores is not None)
                else []
            ),
            "faithfulness": faithfulness,
            "unk_count": tr.unk_count,
            "unk_ratio": round(float(tr.unk_ratio), 4),
            "warnings": list(tr.warnings),
            "seconds": result.elapsed_seconds,
            "figures": {
                "heads": f"/api/figure/{analysis_id}/03_heads_grid.png",
                "layers": f"/api/figure/{analysis_id}/04_layer_evolution.png",
                "words": f"/api/figure/{analysis_id}/05_word_importance.png",
                "pipeline": "/api/pipeline.png",
            },
        }
