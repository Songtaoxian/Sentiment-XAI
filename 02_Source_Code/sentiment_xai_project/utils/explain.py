"""词级归因策略（OOP 抽象基类 + 策略模式）与忠实度定量评估。

归因方法对照：
    - 方案 A (LastLayerAttributor)       : 最后一层 [CLS] 多头平均注意力
    - 方案 B (AttentionRolloutAttributor): 跨层 Attention Rollout（Abnar & Zuidema, 2020）
    - 方案 C (OcclusionAttributor)       : Batched Leave-One-Out 因果遮蔽归因（ΔP）
    - 方案 D (GradientInputAttributor)   : Gradient × Input 输入嵌入梯度归因
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from utils.attention_trace import AttentionTracer
from utils.schemas import AttributionResult, TraceResult


def align_subwords(tokens: Sequence[str]) -> Tuple[List[str], List[Tuple[int, int]]]:
    """将 BERT subword（## 开头）还原为原始词，并返回每个词的 token 左闭右开区间。"""
    words: List[str] = []
    spans: List[Tuple[int, int]] = []
    cur_word = ""
    cur_start = -1
    cur_end = -1

    for idx, token in enumerate(tokens):
        if token in ("[CLS]", "[SEP]"):
            continue
        if token.startswith("##"):
            if cur_word == "":
                cur_word = token[2:]
                cur_start = idx
                cur_end = idx + 1
            else:
                cur_word += token[2:]
                cur_end = idx + 1
        else:
            if cur_word != "":
                words.append(cur_word)
                spans.append((cur_start, cur_end))
            cur_word = token
            cur_start = idx
            cur_end = idx + 1

    if cur_word != "":
        words.append(cur_word)
        spans.append((cur_start, cur_end))

    return words, spans


def aggregate_subword_scores(
    token_scores: Sequence[float],
    word_spans: Sequence[Tuple[int, int]],
    reducer: str = "sum",
) -> np.ndarray:
    """按词区间聚合 subword 分数（支持 sum / mean / max）。"""
    if not word_spans:
        return np.array([], dtype=np.float64)

    arr = np.asarray(token_scores, dtype=np.float64)
    out = np.empty(len(word_spans), dtype=np.float64)
    for i, (s, e) in enumerate(word_spans):
        seg = arr[s:e]
        if reducer == "mean":
            out[i] = float(seg.mean())
        elif reducer == "max":
            out[i] = float(seg.max())
        else:
            out[i] = float(seg.sum())
    return out


def normalize_non_negative(scores: np.ndarray) -> np.ndarray:
    """将非负数组按最大值归一化到 [0, 1]，空数组或全零安全返回。"""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return arr
    max_val = float(arr.max())
    if max_val > 0.0:
        return arr / max_val
    return np.zeros_like(arr, dtype=np.float64)


def merge_subwords(
    tokens: Sequence[str], attn_scores: Sequence[float], reducer: str = "sum"
) -> Tuple[List[str], np.ndarray]:
    """向后兼容函数：合并 BERT subword 并按最大值归一化权重到 [0, 1]。"""
    words, spans = align_subwords(tokens)
    raw = aggregate_subword_scores(attn_scores, spans, reducer=reducer)
    return words, normalize_non_negative(raw)


# ======================================================================
# 归因策略抽象基类（Strategy Pattern + Template Method）
# ======================================================================
class BaseAttributor(ABC):
    """所有词级归因方法的统一抽象基类。"""

    key: str = ""
    name: str = ""
    description: str = ""

    def explain(
        self,
        trace: TraceResult,
        words: List[str],
        word_spans: List[Tuple[int, int]],
        model=None,
        tokenizer=None,
    ) -> AttributionResult:
        """模板方法：统一处理空词兜底与 AttributionResult 封装。"""
        if not words:
            empty = np.array([], dtype=np.float64)
            return AttributionResult(
                key=self.key,
                name=self.name,
                description=self.description,
                words=[],
                scores=empty,
                raw_scores=empty,
            )

        norm_scores, raw_scores = self.compute_word_scores(
            trace=trace,
            words=words,
            word_spans=word_spans,
            model=model,
            tokenizer=tokenizer,
        )
        return AttributionResult(
            key=self.key,
            name=self.name,
            description=self.description,
            words=list(words),
            scores=np.asarray(norm_scores, dtype=np.float64),
            raw_scores=(
                np.asarray(raw_scores, dtype=np.float64)
                if raw_scores is not None
                else None
            ),
        )

    @abstractmethod
    def compute_word_scores(
        self,
        trace: TraceResult,
        words: List[str],
        word_spans: List[Tuple[int, int]],
        model=None,
        tokenizer=None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """子类实现具体归因算法，返回 (归一化 [0,1] 分数, 可选原始有符号分数)。"""


class LastLayerAttributor(BaseAttributor):
    """方案 A：最后一层 [CLS] 行多头平均注意力 + subword 合并。"""

    key = "last_layer"
    name = "A：最后一层多头平均"
    description = "取最后一层 [CLS] 对各 token 的 12 头平均注意力权重并合并 subword。"

    def __init__(self, reducer: str = "sum") -> None:
        self.reducer = reducer

    def compute_word_scores(
        self, trace, words, word_spans, model=None, tokenizer=None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        last_row = trace.attn_layers[-1].mean(axis=0)[0]
        raw = aggregate_subword_scores(last_row, word_spans, reducer=self.reducer)
        return normalize_non_negative(raw), raw


class AttentionRolloutAttributor(BaseAttributor):
    """方案 B：跨层 Attention Rollout（Abnar & Zuidema, 2020）。"""

    key = "rollout"
    name = "B：attention rollout"
    description = "按 Ã_l = 0.5·A_l + 0.5·I 补残差并跨 6 层连乘，观察信息流向 [CLS]。"

    def __init__(self, add_residual: bool = True, reducer: str = "sum") -> None:
        self.add_residual = add_residual
        self.reducer = reducer

    def compute_word_scores(
        self, trace, words, word_spans, model=None, tokenizer=None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        roll_row = AttentionTracer.compute_rollout(
            trace.attn_layers, add_residual=self.add_residual
        )[0]
        raw = aggregate_subword_scores(roll_row, word_spans, reducer=self.reducer)
        return normalize_non_negative(raw), raw


class OcclusionAttributor(BaseAttributor):
    """方案 C：Batched Leave-One-Out 因果遮蔽归因（ΔP = P(y|x) - P(y|x_\\i)）。"""

    key = "occlusion"
    name = "C：因果遮蔽 (Occlusion)"
    description = "逐词替换为 [MASK] 做一次批量前向，量化删掉该词后预测概率的真实变化 ΔP。"

    def __init__(self, batch_size: int = 32) -> None:
        self.batch_size = batch_size

    @torch.no_grad()
    def compute_word_scores(
        self, trace, words, word_spans, model=None, tokenizer=None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if model is None or tokenizer is None:
            raise ValueError("OcclusionAttributor 需要提供 model 与 tokenizer。")

        mask_id = getattr(tokenizer, "mask_token_id", None)
        if mask_id is None:
            mask_id = getattr(tokenizer, "unk_token_id", 100)

        n_words = len(word_spans)
        base_ids = trace.input_ids[0]
        base_mask = trace.attention_mask[0]
        device = base_ids.device

        # 构造 [W, T] 批量遮蔽输入，每个样本完整遮蔽一个词的全部 subword
        masked_ids = base_ids.unsqueeze(0).repeat(n_words, 1).clone()
        for w_idx, (s, e) in enumerate(word_spans):
            masked_ids[w_idx, s:e] = int(mask_id)
        masked_attn = base_mask.unsqueeze(0).repeat(n_words, 1)

        probs_list = []
        for start in range(0, n_words, self.batch_size):
            end = min(start + self.batch_size, n_words)
            out = model(
                input_ids=masked_ids[start:end].to(device),
                attention_mask=masked_attn[start:end].to(device),
                output_attentions=False,
                output_hidden_states=False,
            )
            p_pred = torch.softmax(out.logits, dim=-1)[:, trace.pred_idx]
            probs_list.append(p_pred.cpu().numpy())

        masked_probs = np.concatenate(probs_list, axis=0)
        # ΔP > 0：删词后置信度下降（支持当前预测）；ΔP < 0：删词后置信度上升（反向拉扯词）
        delta_p = float(trace.confidence) - masked_probs

        pos_only = np.maximum(delta_p, 0.0)
        if float(pos_only.max()) > 0.0:
            norm = pos_only / float(pos_only.max())
        else:
            norm = normalize_non_negative(np.abs(delta_p))
        return norm, delta_p


class GradientInputAttributor(BaseAttributor):
    """方案 D：Gradient × Input 梯度归因（∂logit_y / ∂e · e，按词区间聚合）。"""

    key = "grad_input"
    name = "D：梯度×输入 (Grad×Input)"
    description = "对目标类 logit 关于词嵌入求梯度并与嵌入向量点积，衡量局部一阶灵敏度。"

    def __init__(self, reducer: str = "sum") -> None:
        self.reducer = reducer

    def compute_word_scores(
        self, trace, words, word_spans, model=None, tokenizer=None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if model is None:
            raise ValueError("GradientInputAttributor 需要提供 model。")

        input_ids = trace.input_ids
        attention_mask = trace.attention_mask

        # 即使外层处于 torch.no_grad() 上下文，此处显式开启局部求导，且不污染模型参数梯度
        with torch.enable_grad():
            word_emb_layer = model.get_input_embeddings()
            inputs_embeds = word_emb_layer(input_ids).detach().requires_grad_(True)
            out = model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                output_attentions=False,
                output_hidden_states=False,
            )
            target_logit = out.logits[0, trace.pred_idx]
            grads = torch.autograd.grad(
                target_logit, inputs_embeds, retain_graph=False, create_graph=False
            )[0]
            # 有符号 Gradient × Input：正值推动目标类 logit 上升，负值反向抑制
            token_signed = (grads * inputs_embeds).sum(dim=-1)[0].detach().cpu().numpy()

        word_signed = aggregate_subword_scores(
            token_signed, word_spans, reducer=self.reducer
        )
        pos_only = np.maximum(word_signed, 0.0)
        if float(pos_only.max()) > 0.0:
            norm = pos_only / float(pos_only.max())
        else:
            norm = normalize_non_negative(np.abs(word_signed))
        return norm, word_signed


# ======================================================================
# 忠实度定量评估（Comprehensiveness ↑ & Sufficiency ↓，DeYoung et al. 2020）
# ======================================================================
class FaithfulnessEvaluator:
    """用单次 batched 前向对比不同归因方法的 Comprehensiveness 与 Sufficiency。"""

    @staticmethod
    @torch.no_grad()
    def evaluate(
        trace: TraceResult,
        word_spans: Sequence[Tuple[int, int]],
        attributions: Dict[str, AttributionResult],
        model,
        tokenizer,
        max_k: int = 2,
    ) -> Dict[str, Dict[str, float]]:
        """对每种归因计算：
        - comprehensiveness = P(y|x) - P(y|x \\ Top-k)（删去重要词后的降幅，越大越忠实）
        - sufficiency       = P(y|x) - P(y|Top-k only)（仅保留重要词后的落差，越小越充分）
        """
        n_words = len(word_spans)
        if n_words == 0 or not attributions:
            return {}

        k = min(max_k, max(1, n_words // 4))
        mask_id = getattr(tokenizer, "mask_token_id", None)
        if mask_id is None:
            mask_id = getattr(tokenizer, "unk_token_id", 100)

        keys = list(attributions.keys())
        m = len(keys)
        base_ids = trace.input_ids[0]
        base_mask = trace.attention_mask[0]
        device = base_ids.device

        # 前 m 行用于 Comprehensiveness（删 Top-k）；后 m 行用于 Sufficiency（只留 Top-k）
        batch_ids = base_ids.unsqueeze(0).repeat(2 * m, 1).clone()
        batch_mask = base_mask.unsqueeze(0).repeat(2 * m, 1)
        top_words_map: Dict[str, List[str]] = {}

        for row_idx, key in enumerate(keys):
            attr = attributions[key]
            use_raw = key in ("occlusion", "grad_input") and attr.raw_scores is not None
            rank_arr = attr.raw_scores if use_raw else attr.scores
            top_indices = np.argsort(-rank_arr)[:k].tolist()
            top_set = set(top_indices)
            top_words_map[key] = [attr.words[i] for i in top_indices]

            # Comprehensiveness：遮蔽 Top-k 词
            for wi in top_indices:
                s, e = word_spans[wi]
                batch_ids[row_idx, s:e] = int(mask_id)

            # Sufficiency：遮蔽除 Top-k 外的全部正文词
            for wi, (s, e) in enumerate(word_spans):
                if wi not in top_set:
                    batch_ids[m + row_idx, s:e] = int(mask_id)

        out = model(
            input_ids=batch_ids.to(device),
            attention_mask=batch_mask.to(device),
            output_attentions=False,
            output_hidden_states=False,
        )
        probs = torch.softmax(out.logits, dim=-1)[:, trace.pred_idx].cpu().numpy()

        metrics: Dict[str, Dict[str, float]] = {}
        for row_idx, key in enumerate(keys):
            comp = float(trace.confidence) - float(probs[row_idx])
            suff = float(trace.confidence) - float(probs[m + row_idx])
            attributions[key].comprehensiveness = comp
            attributions[key].sufficiency = suff
            attributions[key].top_k_words = top_words_map[key]
            metrics[key] = {"comprehensiveness": comp, "sufficiency": suff}
        return metrics
