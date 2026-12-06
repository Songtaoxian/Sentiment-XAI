"""逐层、逐头地复现 self-attention 的完整计算流程（OOP 引擎 + 兼容包装）。

计算链路：
    X_l  --W_Q/W_K/W_V-->  Q, K, V             ([T,768] -> [T,768])
         --拆头-------->  [H, T, 64]
         --S_raw = Q K^T------> [H, T, T]      (未缩放原始匹配度)
         --S = S_raw / sqrt(d_k)--> [H, T, T]  (缩放后打分)
         --softmax(-1)----> A      [H, T, T]   (注意力权重, 每行和=1)
         --C = A V--------> [H, T, 64]         (上下文向量)
         --拼头 + W_O-----> [T, 768]
         --残差 + LayerNorm-> sa_output  ([T,768])

核心类 AttentionTracer 通过上下文管理器自动挂载/卸载 forward hook，
单次前向即可完成全部 6 层中间张量的捕获、手工复算与 0.00e+00 级数值校验。
"""

from contextlib import contextmanager
import math
import os
from typing import Dict, Iterable, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # 见 model_loader.py 的说明

import numpy as np
import torch

from utils.schemas import LayerMetrics, LayerTrace, TraceResult

UNK_WARNING_THRESHOLD = 0.20


class AttentionTracer:
    """封装 DistilBERT 自注意力全流程追踪、数值校验与头熵统计。"""

    def __init__(
        self,
        model,
        tokenizer,
        max_tokens: Optional[int] = None,
        unk_warning_threshold: float = UNK_WARNING_THRESHOLD,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.unk_warning_threshold = unk_warning_threshold

        cfg = model.config
        self.n_layers: int = int(cfg.n_layers)
        self.n_heads: int = int(cfg.n_heads)
        self.dim: int = int(cfg.dim)
        self.head_dim: int = self.dim // self.n_heads
        self.max_position_embeddings: int = int(
            getattr(cfg, "max_position_embeddings", 512)
        )

    def validate_and_tokenize(
        self, text: str, max_tokens: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """分词并校验序列长度（至少含 1 个非特殊 token，且不超模型/接口上限）。"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=True,
        )
        t = int(inputs["input_ids"].shape[1])
        if t <= 2:
            raise ValueError("输入中不包含有效文本 token，请输入可读文字。")

        eff_max = max_tokens if max_tokens is not None else self.max_tokens
        limit = (
            min(eff_max, self.max_position_embeddings)
            if eff_max is not None
            else self.max_position_embeddings
        )
        if t > limit:
            raise ValueError(
                f"文本太长（T = {t} 个 subword）。请把输入控制在 {limit} 个 subword 以内。"
            )
        return inputs

    @contextmanager
    def _capture_layers(self, layer_indices: Iterable[int]):
        """在指定层挂载 forward hook 捕获 q/k/v 与 sa_layer_norm，退出时保证卸载。"""
        store: Dict[int, Dict[str, torch.Tensor]] = {
            idx: {} for idx in layer_indices
        }
        handles = []
        for idx in store:
            block = self.model.distilbert.transformer.layer[idx]
            for name in ("q_lin", "k_lin", "v_lin"):
                mod = getattr(block.attention, name)
                handles.append(
                    mod.register_forward_hook(
                        (
                            lambda l_i, key: lambda m, i, o: store[l_i].__setitem__(
                                key, o
                            )
                        )(idx, name)
                    )
                )
            handles.append(
                block.sa_layer_norm.register_forward_hook(
                    (
                        lambda l_i: lambda m, i, o: store[l_i].__setitem__(
                            "tape_sa_out", o
                        )
                    )(idx)
                )
            )
        try:
            yield store
        finally:
            for h in handles:
                h.remove()

    def _recompute_layer(
        self,
        layer_idx: int,
        x_in: torch.Tensor,
        captured: Dict[str, torch.Tensor],
        ref_weights: torch.Tensor,
    ) -> LayerTrace:
        """基于 hook 捕获的 q/k/v 复现完整 self-attention 并校验误差。"""
        block = self.model.distilbert.transformer.layer[layer_idx]
        q, k, v = captured["q_lin"], captured["k_lin"], captured["v_lin"]
        b, t, d = q.shape

        # --- 拆头：[1,T,768] -> [1,H,T,64] ---
        qh = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        kh = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        vh = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        # --- 打分（未缩放） + 缩放（÷√d_k） + softmax ---
        raw_scores = torch.matmul(qh, kh.transpose(-1, -2))
        scores = raw_scores / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)

        # --- 加权求和 V -> 上下文 ---
        ctx = torch.matmul(weights, vh)
        ctx_cat = ctx.transpose(1, 2).contiguous().view(b, t, d)

        # --- 输出投影 + 残差 + LayerNorm ---
        attn_out = block.attention.out_lin(ctx_cat)
        sa_out = block.sa_layer_norm(attn_out + x_in)

        # --- 校验：手工链路 vs 模型内部 ---
        diff_weights = (weights[0] - ref_weights).abs().max().item()
        diff_sa = (sa_out - captured["tape_sa_out"]).abs().max().item()
        row_sums = weights.sum(-1)

        metrics = LayerMetrics(
            attn_weights_max_abs_diff=diff_weights,
            residual_ln_max_abs_diff=diff_sa,
            row_sum_min=row_sums.min().item(),
            row_sum_max=row_sums.max().item(),
        )
        return LayerTrace(
            layer=layer_idx,
            x_in=x_in,
            q=q,
            k=k,
            v=v,
            qh=qh,
            kh=kh,
            vh=vh,
            raw_scores=raw_scores,
            scores=scores,
            weights=weights,
            ctx=ctx,
            ctx_cat=ctx_cat,
            attn_out=attn_out,
            sa_out=sa_out,
            metrics=metrics,
        )

    def _inspect_unk_warnings(self, tokens: List[str]) -> Tuple[int, float, List[str]]:
        """统计正文 token 中的 [UNK] 比例，超阈值时返回友好预警。"""
        content_tokens = tokens[1:-1] if len(tokens) > 2 else tokens
        unk_token = getattr(self.tokenizer, "unk_token", "[UNK]") or "[UNK]"
        unk_count = sum(1 for tok in content_tokens if tok == unk_token)
        unk_ratio = unk_count / len(content_tokens) if content_tokens else 0.0

        warnings: List[str] = []
        if unk_ratio >= self.unk_warning_threshold:
            warnings.append(
                f"检测到 {unk_count}/{len(content_tokens)}（{unk_ratio * 100:.0f}%）个 "
                f"{unk_token} 未知词：当前底层模型为英文 SST-2 专用模型，"
                "非英文或生僻符号输入的预测与归因结果可能不可靠。"
            )
        return unk_count, unk_ratio, warnings

    @torch.no_grad()
    def trace(
        self,
        text: str,
        layer_indices: Optional[Iterable[int]] = None,
        max_tokens: Optional[int] = None,
    ) -> TraceResult:
        """单次前向追踪指定层（默认全部 6 层），返回强类型 TraceResult。"""
        inputs = self.validate_and_tokenize(text, max_tokens=max_tokens)
        target_layers = (
            list(layer_indices)
            if layer_indices is not None
            else list(range(self.n_layers))
        )

        with self._capture_layers(target_layers) as store:
            outputs = self.model(
                **inputs,
                output_attentions=True,
                output_hidden_states=True,
            )

        layers_map: Dict[int, LayerTrace] = {}
        for l_idx in target_layers:
            layers_map[l_idx] = self._recompute_layer(
                layer_idx=l_idx,
                x_in=outputs.hidden_states[l_idx],
                captured=store[l_idx],
                ref_weights=outputs.attentions[l_idx][0],
            )

        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        probs = torch.softmax(outputs.logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        cfg = self.model.config
        labels = [cfg.id2label[i] for i in sorted(cfg.id2label)]
        pos_rows = int(self.model.distilbert.embeddings.position_embeddings.weight.shape[0])
        unk_count, unk_ratio, warnings = self._inspect_unk_warnings(tokens)

        return TraceResult(
            text=text,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            tokens=tokens,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            dim=self.dim,
            h0=outputs.hidden_states[0],
            attn_layers=stack_attention(outputs),
            probs=probs.cpu().numpy(),
            pred_idx=pred_idx,
            pred_label=cfg.id2label[pred_idx],
            confidence=float(probs[pred_idx].item()),
            labels=labels,
            pos_rows=pos_rows,
            layers=layers_map,
            unk_count=unk_count,
            unk_ratio=unk_ratio,
            warnings=warnings,
        )

    @staticmethod
    def compute_rollout(attn_layers: np.ndarray, add_residual: bool = True) -> np.ndarray:
        """Abnar & Zuidema (2020) Attention Rollout：跨层累积注意力矩阵 [T, T]。"""
        n_layers, _, t, _ = attn_layers.shape
        result = np.eye(t, dtype=np.float64)
        for l in range(n_layers):
            a = attn_layers[l].mean(axis=0).astype(np.float64)
            if add_residual:
                a = 0.5 * a + 0.5 * np.eye(t, dtype=np.float64)
            a = a / a.sum(axis=-1, keepdims=True)
            result = a @ result
        return result

    @staticmethod
    def compute_head_entropy(weights: np.ndarray) -> np.ndarray:
        """返回每个头的归一化熵（0=只看一个 token，1=均匀分散）。"""
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim == 2:
            w = w[None, ...]
        h, t, _ = w.shape
        if t <= 1:
            return np.zeros(h, dtype=np.float64)
        ent = -(w * np.log(np.clip(w, 1e-12, None))).sum(axis=-1)
        return ent.mean(axis=-1) / math.log(t)

    @staticmethod
    def pick_peaked_head(weights: np.ndarray) -> Tuple[int, int]:
        """挑出 [CLS] 行峰值最高的头，返回 (head_idx, token_idx)。"""
        cls_rows = np.asarray(weights)[:, 0, :]
        flat = cls_rows.argmax(axis=-1)
        peak = cls_rows.max(axis=-1)
        head = int(peak.argmax())
        return head, int(flat[head])


# ----------------------------------------------------------------------
# 向后兼容的函数式薄包装
# ----------------------------------------------------------------------
@torch.no_grad()
def forward_pass(model, tokenizer, text: str, max_tokens: Optional[int] = None):
    """编码文本并返回 (inputs, outputs)。outputs 含 attentions 和 hidden_states。"""
    tracer = AttentionTracer(model, tokenizer, max_tokens=max_tokens)
    inputs = tracer.validate_and_tokenize(text, max_tokens=max_tokens)
    outputs = model(
        **inputs,
        output_attentions=True,
        output_hidden_states=True,
    )
    return inputs, outputs


def stack_attention(outputs) -> np.ndarray:
    """把各层注意力堆成 numpy 数组，形状 [层数 L, 头数 H, T, T]。"""
    return np.stack([a[0].cpu().numpy() for a in outputs.attentions])


def pick_focus_token(cls_row, t: int) -> int:
    """挑出 [CLS] 行除 [CLS]/[SEP] 外权重最高的实词下标。"""
    if t <= 2:
        return 0
    return int(max(range(1, t - 1), key=lambda i: float(cls_row[i])))


def trace_all_layers(
    model, tokenizer, text: str, max_tokens: Optional[int] = None
) -> Dict[str, object]:
    """兼容旧接口：单次前向追踪全部层，返回 dict。"""
    tracer = AttentionTracer(model, tokenizer, max_tokens=max_tokens)
    return tracer.trace(text, max_tokens=max_tokens).to_legacy_dict()


def trace_layer(
    model,
    tokenizer,
    text: str,
    layer: Optional[int] = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, object]:
    """兼容旧接口：追踪第 layer 层，返回扁平 dict。"""
    tracer = AttentionTracer(model, tokenizer, max_tokens=max_tokens)
    target = tracer.n_layers - 1 if layer is None else layer
    res = tracer.trace(text, layer_indices=[target], max_tokens=max_tokens)
    layer_dict = res.get_layer(target).to_legacy_dict()
    return {
        "tokens": res.tokens,
        "layer": target,
        "n_heads": res.n_heads,
        "head_dim": res.head_dim,
        "n_layers": res.n_layers,
        "h0": res.h0,
        "attn_layers": res.attn_layers,
        "probs": res.probs,
        "pred_label": res.pred_label,
        "confidence": res.confidence,
        **layer_dict,
    }


def attention_rollout(attn_layers: np.ndarray, add_residual: bool = True) -> np.ndarray:
    return AttentionTracer.compute_rollout(attn_layers, add_residual=add_residual)


def head_entropy(weights: np.ndarray) -> np.ndarray:
    return AttentionTracer.compute_head_entropy(weights)


def pick_peaked_head(weights: np.ndarray) -> Tuple[int, int]:
    return AttentionTracer.pick_peaked_head(weights)
