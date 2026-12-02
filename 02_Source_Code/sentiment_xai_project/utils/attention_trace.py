"""逐层、逐头地复现 self-attention 的完整计算流程。

这个模块不做"重新实现模型"，而是把模型内部算过一遍的东西
按步骤拆出来，并且在每一步都和张量形状、数值对得上：

    X_l  --W_Q/W_K/W_V-->  Q, K, V             ([T,768] -> [T,768])
         --拆头-------->  [H, T, 64]
         --S_raw = Q K^T------> [H, T, T]      (未缩放原始匹配度)
         --S = S_raw / sqrt(d_k)--> [H, T, T]  (缩放后打分)
         --softmax(-1)----> A      [H, T, T]   (注意力权重, 每行和=1)
         --C = A V--------> [H, T, 64]         (上下文向量)
         --拼头 + W_O-----> [T, 768]
         --残差 + LayerNorm-> sa_output  ([T,768])

为了证明这条链路不是"编"出来的，模块会把手工计算的
(a) 注意力权重 与模型返回的 outputs.attentions 对比，
(b) 残差+LayerNorm 输出 与模型内部 sa_layer_norm 的原始输出对比，
并给出最大绝对误差（应小于 1e-6）。
"""

import math
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # 见 model_loader.py 的说明

import numpy as np
import torch


# ----------------------------------------------------------------------
# 基础：分词与校验 + 一次前向拿到所有层的 hidden_states / attentions
# ----------------------------------------------------------------------
def _tokenize_and_validate(model, tokenizer, text, max_tokens=None):
    """分词并校验序列长度（至少含 1 个非特殊 token，且不超模型/接口上限）。"""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
    )
    t = int(inputs["input_ids"].shape[1])
    if t <= 2:
        raise ValueError("输入中不包含有效文本 token，请输入可读文字。")

    max_pos = int(getattr(model.config, "max_position_embeddings", 512))
    limit = min(max_tokens, max_pos) if max_tokens is not None else max_pos
    if t > limit:
        raise ValueError(
            f"文本太长（T = {t} 个 subword）。请把输入控制在 {limit} 个 subword 以内。"
        )
    return inputs


@torch.no_grad()
def forward_pass(model, tokenizer, text, max_tokens=None):
    """编码文本并返回 (inputs, outputs)。outputs 含 attentions 和 hidden_states。"""
    inputs = _tokenize_and_validate(model, tokenizer, text, max_tokens=max_tokens)
    outputs = model(
        **inputs,
        output_attentions=True,
        output_hidden_states=True,
    )
    return inputs, outputs


def stack_attention(outputs):
    """把各层注意力堆成 numpy 数组，形状 [层数 L, 头数 H, T, T]。"""
    # outputs.attentions[i] 形状为 [batch=1, H, T, T]
    return np.stack([a[0].cpu().numpy() for a in outputs.attentions])


def pick_focus_token(cls_row, t):
    """挑出 [CLS] 行除 [CLS]/[SEP] 外权重最高的实词下标。"""
    if t <= 2:
        return 0
    return int(max(range(1, t - 1), key=lambda i: float(cls_row[i])))


def _recompute_layer(block, x_in, captured, ref_weights, n_heads, head_dim):
    """基于单层 hook 捕获的 q/k/v 复现完整 self-attention 链路并与内部输出校验。"""
    q, k, v = captured["q_lin"], captured["k_lin"], captured["v_lin"]
    b, t, d = q.shape

    # --- 拆头：[1,T,768] -> [1,H,T,64] ---
    qh = q.view(b, t, n_heads, head_dim).transpose(1, 2)
    kh = k.view(b, t, n_heads, head_dim).transpose(1, 2)
    vh = v.view(b, t, n_heads, head_dim).transpose(1, 2)

    # --- 打分（未缩放） + 缩放（÷√d_k） + softmax ---
    raw_scores = torch.matmul(qh, kh.transpose(-1, -2))
    scores = raw_scores / math.sqrt(head_dim)
    weights = torch.softmax(scores, dim=-1)

    # --- 加权求和 V -> 上下文 ---
    ctx = torch.matmul(weights, vh)                # [1,H,T,64]
    ctx_cat = ctx.transpose(1, 2).contiguous().view(b, t, d)

    # --- 输出投影 + 残差 + LayerNorm ---
    attn_out = block.attention.out_lin(ctx_cat)
    sa_out = block.sa_layer_norm(attn_out + x_in)

    # --- 校验：手工链路 vs 模型内部 ---
    diff_weights = (weights[0] - ref_weights).abs().max().item()
    diff_sa = (sa_out - captured["tape_sa_out"]).abs().max().item()
    row_sums = weights.sum(-1)

    return {
        "x_in": x_in,
        "q": q,
        "k": k,
        "v": v,
        "qh": qh,
        "kh": kh,
        "vh": vh,
        "raw_scores": raw_scores,
        "scores": scores,
        "weights": weights,
        "ctx": ctx,
        "ctx_cat": ctx_cat,
        "attn_out": attn_out,
        "sa_out": sa_out,
        "metrics": {
            "attn_weights_max_abs_diff": diff_weights,
            "residual_ln_max_abs_diff": diff_sa,
            "row_sum_min": row_sums.min().item(),
            "row_sum_max": row_sums.max().item(),
        },
    }


# ----------------------------------------------------------------------
# 全层单次前向追踪（1 次前向拿齐 6 层全部中间张量与逐层校验）
# ----------------------------------------------------------------------
@torch.no_grad()
def trace_all_layers(model, tokenizer, text, max_tokens=None):
    """单次前向追踪全部层，避免重复执行多次 Transformer 前向传播。"""
    cfg = model.config
    n_layers = cfg.n_layers
    n_heads = cfg.n_heads
    head_dim = cfg.dim // n_heads

    inputs = _tokenize_and_validate(model, tokenizer, text, max_tokens=max_tokens)

    store = {layer_idx: {} for layer_idx in range(n_layers)}
    handles = []
    for layer_idx in range(n_layers):
        block = model.distilbert.transformer.layer[layer_idx]
        for name in ("q_lin", "k_lin", "v_lin"):
            mod = getattr(block.attention, name)
            handles.append(
                mod.register_forward_hook(
                    (lambda l_i, key: lambda m, i, o: store[l_i].__setitem__(key, o))(
                        layer_idx, name
                    )
                )
            )
        handles.append(
            block.sa_layer_norm.register_forward_hook(
                (lambda l_i: lambda m, i, o: store[l_i].__setitem__("tape_sa_out", o))(
                    layer_idx
                )
            )
        )

    try:
        outputs = model(
            **inputs,
            output_attentions=True,
            output_hidden_states=True,
        )
    finally:
        for h in handles:
            h.remove()

    layers_data = {}
    for layer_idx in range(n_layers):
        block = model.distilbert.transformer.layer[layer_idx]
        x_in = outputs.hidden_states[layer_idx]
        ref_weights = outputs.attentions[layer_idx][0]
        layer_trace = _recompute_layer(
            block, x_in, store[layer_idx], ref_weights, n_heads, head_dim
        )
        layer_trace["layer"] = layer_idx
        layers_data[layer_idx] = layer_trace

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    probs = torch.softmax(outputs.logits, dim=1)[0]
    pred_idx = int(torch.argmax(probs).item())

    return {
        "tokens": tokens,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "dim": cfg.dim,
        "h0": outputs.hidden_states[0],
        "attn_layers": stack_attention(outputs),
        "probs": probs.cpu().numpy(),
        "pred_label": cfg.id2label[pred_idx],
        "confidence": float(probs[pred_idx].item()),
        "layers": layers_data,
    }


# ----------------------------------------------------------------------
# 单层全流程追踪（兼容原接口，现同样仅需 1 次前向）
# ----------------------------------------------------------------------
@torch.no_grad()
def trace_layer(model, tokenizer, text, layer=None, max_tokens=None):
    """追踪第 layer 层的完整注意力计算，返回每一步的中间张量。

    返回 dict 的键：
        tokens / layer / n_heads / head_dim / n_layers
        x_in        该层输入 [1,T,768]
        q,k,v       线性投影后 [1,T,768]
        qh,kh,vh    拆头后 [1,H,T,64]
        raw_scores  未缩放原始打分 Q K^T，[1,H,T,T]
        scores      缩放后打分 Q K^T / sqrt(d_k)，[1,H,T,T]
        weights     softmax 后，[1,H,T,T]
        ctx         上下文向量 [1,H,T,64]
        ctx_cat     拼头后 [1,T,768]
        attn_out    W_O 输出 [1,T,768]
        sa_out      残差 + LayerNorm 输出 [1,T,768]
        metrics     与模型内部数值的校验误差
    """
    cfg = model.config
    n_heads = cfg.n_heads
    head_dim = cfg.dim // n_heads
    if layer is None:
        layer = cfg.n_layers - 1

    inputs = _tokenize_and_validate(model, tokenizer, text, max_tokens=max_tokens)

    block = model.distilbert.transformer.layer[layer]
    store = {}
    handles = []
    for name in ("q_lin", "k_lin", "v_lin"):
        mod = getattr(block.attention, name)
        handles.append(
            mod.register_forward_hook(
                (lambda key: lambda m, i, o: store.__setitem__(key, o))(name)
            )
        )
    handles.append(
        block.sa_layer_norm.register_forward_hook(
            lambda m, i, o: store.__setitem__("tape_sa_out", o)
        )
    )

    try:
        outputs = model(
            **inputs,
            output_attentions=True,
            output_hidden_states=True,
        )
    finally:
        for h in handles:
            h.remove()

    x_in = outputs.hidden_states[layer]
    ref_weights = outputs.attentions[layer][0]
    layer_trace = _recompute_layer(
        block, x_in, store, ref_weights, n_heads, head_dim
    )

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    probs = torch.softmax(outputs.logits, dim=1)[0]
    pred_idx = int(torch.argmax(probs).item())

    return {
        "tokens": tokens,
        "layer": layer,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "n_layers": cfg.n_layers,
        "h0": outputs.hidden_states[0],
        "attn_layers": stack_attention(outputs),
        "probs": probs.cpu().numpy(),
        "pred_label": cfg.id2label[pred_idx],
        "confidence": float(probs[pred_idx].item()),
        **layer_trace,
    }


# ----------------------------------------------------------------------
# 跨层：注意力 rollout（把注意力一层层乘起来）
# ----------------------------------------------------------------------
def attention_rollout(attn_layers, add_residual=True):
    """把 L 层的注意力矩阵累乘，得到跨层累积的"信息流动"归因。

    attention rollout:  A_tilde_l = 0.5 A_l + 0.5 I   (残差通路)
                       R = prod_l A_tilde_l, 每步按行归一化
    返回 [T, T]，第 0 行就是 [CLS] 对每个 token 的累积重要性。
    """
    n_layers, _, t, _ = attn_layers.shape
    result = np.eye(t)
    for l in range(n_layers):
        a = attn_layers[l].mean(axis=0)          # 多头平均
        if add_residual:
            a = 0.5 * a + 0.5 * np.eye(t)
        a = a / a.sum(axis=-1, keepdims=True)
        result = a @ result
    return result


# ----------------------------------------------------------------------
# 多头分工：每个头的注意力分布有多"尖"
# ----------------------------------------------------------------------
def head_entropy(weights):
    """返回每个头的归一化熵（0=完全集中在一个 token，1=均匀分散）。

    weights: [H, T, T]，对每个 query 的行算熵，再对 query 取平均。
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 2:
        w = w[None, ...]          # 单头也能传进来
    h, t, _ = w.shape
    if t <= 1:
        return np.zeros(h, dtype=np.float64)
    ent = -(w * np.log(np.clip(w, 1e-12, None))).sum(axis=-1)   # [H, T]
    return ent.mean(axis=-1) / math.log(t)


def pick_peaked_head(weights):
    """挑出 CLS 那一行最"尖"的头，用于教学展示。返回 (head_idx, token_idx)。"""
    cls_rows = np.asarray(weights)[:, 0, :]        # [H, T]
    flat = cls_rows.argmax(axis=-1)
    peak = cls_rows.max(axis=-1)
    head = int(peak.argmax())
    return head, int(flat[head])
