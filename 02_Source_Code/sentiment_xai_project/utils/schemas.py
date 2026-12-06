"""领域数据契约：用强类型 dataclass 描述追踪、归因与完整分析结果。"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class LayerMetrics:
    """单层手工复算结果与模型内部张量的数值校验指标。"""

    attn_weights_max_abs_diff: float
    residual_ln_max_abs_diff: float
    row_sum_min: float
    row_sum_max: float

    def is_verified(self, tol: float = 1e-5) -> bool:
        """两项最大绝对误差均小于容差时返回 True。"""
        return (
            self.attn_weights_max_abs_diff < tol
            and self.residual_ln_max_abs_diff < tol
        )

    def is_bitwise_exact(self) -> bool:
        """是否与模型内部结果逐位完全相同。"""
        return (
            self.attn_weights_max_abs_diff == 0.0
            and self.residual_ln_max_abs_diff == 0.0
        )

    def to_dict(self) -> Dict[str, float]:
        return {
            "attn_weights_max_abs_diff": float(self.attn_weights_max_abs_diff),
            "residual_ln_max_abs_diff": float(self.residual_ln_max_abs_diff),
            "row_sum_min": float(self.row_sum_min),
            "row_sum_max": float(self.row_sum_max),
        }


@dataclass
class LayerTrace:
    """单层 self-attention 的全流程中间张量与校验结果。"""

    layer: int
    x_in: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    qh: torch.Tensor
    kh: torch.Tensor
    vh: torch.Tensor
    raw_scores: torch.Tensor
    scores: torch.Tensor
    weights: torch.Tensor
    ctx: torch.Tensor
    ctx_cat: torch.Tensor
    attn_out: torch.Tensor
    sa_out: torch.Tensor
    metrics: LayerMetrics

    def to_legacy_dict(self) -> Dict[str, object]:
        """转换为旧版 dict 结构，保持对既有脚本的向后兼容。"""
        return {
            "layer": self.layer,
            "x_in": self.x_in,
            "q": self.q,
            "k": self.k,
            "v": self.v,
            "qh": self.qh,
            "kh": self.kh,
            "vh": self.vh,
            "raw_scores": self.raw_scores,
            "scores": self.scores,
            "weights": self.weights,
            "ctx": self.ctx,
            "ctx_cat": self.ctx_cat,
            "attn_out": self.attn_out,
            "sa_out": self.sa_out,
            "metrics": self.metrics.to_dict(),
        }


@dataclass
class TraceResult:
    """单次前向传播的全层追踪结果与分类预测。"""

    text: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    tokens: List[str]
    n_layers: int
    n_heads: int
    head_dim: int
    dim: int
    h0: torch.Tensor
    attn_layers: np.ndarray          # [L, H, T, T]
    probs: np.ndarray                # [C]
    pred_idx: int
    pred_label: str
    confidence: float
    labels: List[str]
    pos_rows: int
    layers: Dict[int, LayerTrace]
    unk_count: int = 0
    unk_ratio: float = 0.0
    warnings: List[str] = field(default_factory=list)

    @property
    def seq_len(self) -> int:
        return len(self.tokens)

    @property
    def last_layer(self) -> LayerTrace:
        return self.layers[self.n_layers - 1]

    def get_layer(self, layer_idx: int) -> LayerTrace:
        return self.layers[layer_idx]

    @property
    def focus_token_idx(self) -> int:
        """最后一层 [CLS] 多头平均注意力最高的实词下标。"""
        t = self.seq_len
        if t <= 2:
            return 0
        cls_last = self.attn_layers[-1].mean(axis=0)[0]
        return int(max(range(1, t - 1), key=lambda i: float(cls_last[i])))

    @property
    def focus_token(self) -> str:
        return self.tokens[self.focus_token_idx]

    def to_legacy_dict(self) -> Dict[str, object]:
        """转换为旧版 trace_all_layers 返回的 dict 结构。"""
        return {
            "tokens": self.tokens,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "head_dim": self.head_dim,
            "dim": self.dim,
            "h0": self.h0,
            "attn_layers": self.attn_layers,
            "probs": self.probs,
            "pred_label": self.pred_label,
            "confidence": self.confidence,
            "unk_count": self.unk_count,
            "unk_ratio": self.unk_ratio,
            "warnings": list(self.warnings),
            "layers": {k: v.to_legacy_dict() for k, v in self.layers.items()},
        }


@dataclass
class AttributionResult:
    """单种归因策略的输出结果（支持归一化分数、原始有符号影响及忠实度指标）。"""

    key: str
    name: str
    description: str
    words: List[str]
    scores: np.ndarray                          # 归一化到 [0, 1]，用于热力图对比
    raw_scores: Optional[np.ndarray] = None     # 可选原始有符号值（如 Occlusion ΔP / Grad×Input）
    comprehensiveness: Optional[float] = None   # 删去 Top-k 词后的置信度降幅（越大越忠实）
    sufficiency: Optional[float] = None         # 仅保留 Top-k 词与原置信度的差值（越小越充分）
    top_k_words: List[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """SentimentXAIPipeline 的完整高层分析输出，统一供给 CLI / Streamlit / Web。"""

    trace: TraceResult
    words: List[str]
    word_spans: List[Tuple[int, int]]
    attributions: Dict[str, AttributionResult]
    example_head: int
    head_top_idx: int
    elapsed_seconds: float

    @property
    def last_layer_attr(self) -> AttributionResult:
        return self.attributions["last_layer"]

    @property
    def rollout_attr(self) -> AttributionResult:
        return self.attributions["rollout"]

    @property
    def occlusion_attr(self) -> Optional[AttributionResult]:
        return self.attributions.get("occlusion")

    @property
    def grad_input_attr(self) -> Optional[AttributionResult]:
        return self.attributions.get("grad_input")


@dataclass
class CounterfactualResult:
    """交互式反事实遮蔽（What-If Masking）对比结果。"""

    text: str
    words: List[str]
    masked_indices: List[int]
    masked_words: List[str]
    orig_label: str
    orig_confidence: float
    orig_probs: List[float]
    new_label: str
    new_confidence: float
    new_probs: List[float]
    labels: List[str]
    orig_class_prob_after: float
    confidence_drop: float
    flipped: bool
    elapsed_ms: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "words": self.words,
            "masked_indices": self.masked_indices,
            "masked_words": self.masked_words,
            "labels": self.labels,
            "orig": {
                "label": self.orig_label,
                "confidence": round(self.orig_confidence, 4),
                "probs": [round(float(p), 4) for p in self.orig_probs],
            },
            "counterfactual": {
                "label": self.new_label,
                "confidence": round(self.new_confidence, 4),
                "probs": [round(float(p), 4) for p in self.new_probs],
            },
            "orig_class_prob_after": round(self.orig_class_prob_after, 4),
            "confidence_drop": round(self.confidence_drop, 4),
            "flipped": self.flipped,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }
