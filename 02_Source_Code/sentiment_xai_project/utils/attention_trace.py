"""逐层、逐头地复现 self-attention 的完整计算流程。

这个模块不做"重新实现模型"，而是把模型内部算过一遍的东西
按步骤拆出来，并且在每一步都和张量形状、数值对得上：

    X_l  --W_Q/W_K/W_V-->  Q, K, V        ([T,768] -> [T,768])
         --拆头-------->  [H, T, 64]
         --S = Q K^T / sqrt(d_k)--> [H, T, T]      (原始匹配度)
         --softmax(-1)----> A      [H, T, T]      (注意力权重, 每行和=1)
         --C = A V--------> [H, T, 64]            (上下文向量)
         --拼头 + W_O-----> [T, 768]
         --残差 + LayerNorm-> sa_output  ([T,768])

为了证明这条链路不是"编"出来的，模块最后会把手工计算的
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
# 基础：一次前向，拿到所有层的 hidden_states / attentions
# ----------------------------------------------------------------------
@torch.no_grad()
def forward_pass(model, tokenizer, text):
    """编码文本并返回 (inputs, outputs)。outputs 含 attentions 和 hidden_states。"""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
    )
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


# ----------------------------------------------------------------------
# 单层全流程追踪
# ----------------------------------------------------------------------
def trace_layer(model, tokenizer, text, layer=None):
    """追踪第 layer 层的完整注意力计算，返回每一步的中间张量。

    返回 dict 的键：
        tokens / layer / n_heads / head_dim
        x_in      该层输入 [1,T,768]
        q,k,v     线性投影后 [1,T,768]
        qh,kh,vh  拆头后 [1,H,T,64]
        scores    Q K^T / sqrt(d_k)，[1,H,T,T]
        weights   softmax 后，[1,H,T,T]
        ctx       上下文向量 [1,H,T,64]
        ctx_cat   拼头后 [1,T,768]
        attn_out  W_O 输出 [1,T,768]
        sa_out    残差 + LayerNorm 输出 [1,T,768]
        metrics   与模型内部数值的校验误差
    """
    cfg = model.config
    n_heads = cfg.n_heads
    head_dim = cfg.dim // n_heads
    if layer is None:
        layer = cfg.n_layers - 1

    inputs, outputs = forward_pass(model, tokenizer, text)
    x_in = outputs.hidden_states[layer]            # 该 block 的输入

    # --- 用 forward hook 抓取 q_lin / k_lin / v_lin 的真实输出 ---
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
    # 同时抓 sa_layer_norm（残差 + LN）的原始输出，用于最后校验
    handles.append(
        block.sa_layer_norm.register_forward_hook(
            lambda m, i, o: store.__setitem__("tape_sa_out", o)
        )
    )
    try:
        with torch.no_grad():
            model(**inputs, output_attentions=True)
    finally:
        for h in handles:
            h.remove()

    q, k, v = store["q_lin"], store["k_lin"], store["v_lin"]
    b, t, d = q.shape

    # --- 拆头：[1,T,768] -> [1,H,T,64] ---
    qh = q.view(b, t, n_heads, head_dim).transpose(1, 2)
    kh = k.view(b, t, n_heads, head_dim).transpose(1, 2)
    vh = v.view(b, t, n_heads, head_dim).transpose(1, 2)

    # --- 打分 + 缩放 + softmax ---
    scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(head_dim)
    weights = torch.softmax(scores, dim=-1)

    # --- 加权求和 V -> 上下文 ---
    ctx = torch.matmul(weights, vh)                # [1,H,T,64]
    ctx_cat = ctx.transpose(1, 2).contiguous().view(b, t, d)

    # --- 输出投影 + 残差 + LayerNorm ---
    attn_out = block.attention.out_lin(ctx_cat)
    sa_out = block.sa_layer_norm(attn_out + x_in)

    # --- 校验：手工链路 vs 模型内部 ---
    ref_weights = outputs.attentions[layer][0]
    diff_weights = (weights[0] - ref_weights).abs().max().item()
    diff_sa = (sa_out - store["tape_sa_out"]).abs().max().item()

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
        "pred_label": model.config.id2label[pred_idx],
        "confidence": float(probs[pred_idx].item()),
        "x_in": x_in,
        "q": q, "k": k, "v": v,
        "qh": qh, "kh": kh, "vh": vh,
        "scores": scores,
        "weights": weights,
        "ctx": ctx,
        "ctx_cat": ctx_cat,
        "attn_out": attn_out,
        "sa_out": sa_out,
        "metrics": {
            "attn_weights_max_abs_diff": diff_weights,
            "residual_ln_max_abs_diff": diff_sa,
            "row_sum_min": weights.sum(-1).min().item(),
            "row_sum_max": weights.sum(-1).max().item(),
        },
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
    _, t, _ = w.shape
    ent = -(w * np.log(np.clip(w, 1e-12, None))).sum(axis=-1)   # [H, T]
    return ent.mean(axis=-1) / math.log(t)


def pick_peaked_head(weights):
    """挑出 CLS 那一行最"尖"的头，用于教学展示。返回 (head_idx, token_idx)。"""
    cls_rows = np.asarray(weights)[:, 0, :]        # [H, T]
    flat = cls_rows.argmax(axis=-1)
    peak = cls_rows.max(axis=-1)
    head = int(peak.argmax())
    return head, int(flat[head])
