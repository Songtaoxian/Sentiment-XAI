"""Sentiment Analysis + XAI：把注意力机制的完整流程跑一遍给你看。

一次运行会打印 10 个阶段的中间结果，并导出 5 张图到 output/：
    [0] 分词          [1] 词嵌入 + 位置嵌入
    [2] Q / K / V     [3] 打分 Q·Kᵀ        [4] 缩放 ÷√d_k
    [5] softmax       [6] 加权求和 A·V      [7] 输出投影 + 残差 + LN（含校验）
    [8] 6 层演化      [9] 词级归因（最后一层 vs attention rollout）
"""

import numpy as np

from utils.model_loader import load_model
from utils.attention_trace import (
    trace_layer,
    attention_rollout,
    head_entropy,
    pick_focus_token,
    pick_peaked_head,
)
from utils.explain import merge_subwords
from utils.visualizer import (
    print_highlight_text,
    plot_pipeline,
    plot_mechanism,
    plot_heads_grid,
    plot_layer_evolution,
    plot_word_importance,
    plot_heatmap,
)


def hr(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def shape(t):
    return "×".join(str(s) for s in tuple(t.shape))


def explain_once(model, tokenizer, text):
    tr = trace_layer(model, tokenizer, text)      # 追踪最后一层（1 次前向）
    tokens = tr["tokens"]
    t = len(tokens)
    heads, dk = tr["n_heads"], tr["head_dim"]
    attn = tr["attn_layers"]                      # [L, H, T, T]

    # ---------- [0] 分词 ----------
    hr(f"[0] 分词：{text}")
    print(f"    切出来的 subword 序列（T = {t}）：")
    print("    " + "  ".join(f"{i}:{tok}" for i, tok in enumerate(tokens)))
    print("    注意 ## 前缀 = 一个词的后续片段，后面会被合并回原词。")

    # ---------- [1] 嵌入 ----------
    hr("[1] 词嵌入 + 位置嵌入")
    h0 = tr["h0"]
    pos_emb = model.distilbert.embeddings.position_embeddings
    print(f"    词嵌入   word_emb   : [T,768]  -> 送入 block 前是 {shape(h0)}")
    print(f"    位置嵌入 pos_emb    : [{pos_emb.weight.shape[0]},768]，第 i 行只由位置 i 决定")
    print(f"    两者相加后 X_l 的 L2 范数（前 4 个位置）："
          f"{[round(float(h0[0, i].norm()), 2) for i in range(min(4, t))]}")
    print("    → 同一个词放在不同位置，输入向量不同；这是注意力本身无法提供顺序信息、")
    print("      必须靠位置编码补上的原因。")

    # ---------- [2] Q / K / V ----------
    hr("[2] 线性投影：把 X_l 变成 Query / Key / Value")
    print(f"    Q = X_l · W_Q  → {shape(tr['q'])}   拆头后 {shape(tr['qh'])}")
    print(f"    K = X_l · W_K  → {shape(tr['k'])}   拆头后 {shape(tr['kh'])}")
    print(f"    V = X_l · W_V  → {shape(tr['v'])}   拆头后 {shape(tr['vh'])}")
    print(f"    H = {heads} 个头，每头 d_k = {dk}（768 = 12 × 64）")

    # 关注的词：最后一层 [CLS] 平均注意力最高的实词
    cls_last = attn[-1].mean(axis=0)[0]
    focus = pick_focus_token(cls_last, t)
    head_idx, head_top = pick_peaked_head(tr["weights"][0].cpu().numpy())

    # query = [CLS], key = focus，与下方阶段 [3]/[4]/[5] 的 [CLS] 行严格一致
    q_cls = tr["qh"][0, head_idx, 0]
    k_focus = tr["kh"][0, head_idx, focus]
    raw_dot = q_cls @ k_focus
    print(f"    例：第 H{head_idx} 头里，Q[CLS] 与 K[{tokens[focus]!r}] 的原始内积 = {raw_dot.item():.3f}"
          f"（除以 √{dk} 后 = {raw_dot.item() / (dk ** 0.5):+.3f}）")
    print("    → 内积越大，说明「这个 key 提供的信息」和「[CLS] 这个 query 想找的东西」越对得上。")

    # ---------- [3] 打分（未缩放） ----------
    hr("[3] 打分矩阵 S_raw = Q · Kᵀ（未缩放）")
    raw_all = tr["raw_scores"][0].cpu().numpy()   # [H, T, T]
    s_all = tr["scores"][0].cpu().numpy()         # [H, T, T]，已除以 √d_k
    print(f"    形状：{raw_all.shape}（12 个独立的 T×T 矩阵，每个头一份）")
    print(f"    数值范围：{raw_all.min():.2f} ~ {raw_all.max():.2f}")
    raw_row = raw_all[head_idx, 0]
    top_raw = np.argsort(-raw_row)[:5]
    print(f"    H{head_idx} 里 [CLS] 这一行的未缩放原始打分前 5：")
    for i in top_raw:
        print(f"        {tokens[i]:>12s}  {raw_row[i]:+.3f}")

    # ---------- [4] 缩放 ----------
    hr(f"[4] 缩放：S = S_raw / √d_k（√{dk} = {dk ** 0.5:.1f}）")
    scaled_row = s_all[head_idx, 0]
    print(f"    缩放前（Q·Kᵀ）这一行的标准差 = {raw_row.std():.3f}，"
          f"缩放后（÷√{dk}） = {scaled_row.std():.3f}")
    print(f"    缩放后范围：{s_all.min():.2f} ~ {s_all.max():.2f}")
    print("    为什么要缩放：d_k 越大，内积的方差越大，softmax 会被推成近似 one-hot，")
    print("    梯度几乎消失。除以 √d_k 把方差拉回 1 附近，注意力才不会退化。")

    # ---------- [5] softmax ----------
    hr("[5] softmax(dim = -1)：打分 → 权重")
    w_all = tr["weights"][0].cpu().numpy()
    print(f"    形状 {w_all.shape}；每行求和 = {w_all.sum(-1).min():.4f} ~ {w_all.sum(-1).max():.4f}")
    prow = w_all[head_idx, 0]
    top_w = np.argsort(-prow)[:5]
    print(f"    H{head_idx} 里 [CLS] 这一行 softmax 后（前 5）：")
    for i in top_w:
        key = tokens[i]
        note = "  ← [CLS] 自己" if i == 0 else ("  ← [SEP]" if i == t - 1 else "")
        print(f"        {key:>12s}  {prow[i] * 100:5.1f}%{note}")
    ent = float(head_entropy(w_all[head_idx])[0])
    print(f"    该头平均归一化熵 = {ent:.3f}（0 = 只看一个词，1 = 完全平均看所有词）")

    # ---------- [6] 加权求和 ----------
    hr("[6] 加权求和 C = A · V")
    print(f"    A[{shape(tr['weights'])}] × V[{shape(tr['vh'])}] → C {shape(tr['ctx'])}")
    print("    每一行是一个凸组合：新向量 = 所有位置 V 向量按注意力比例混合。")
    ctx = tr["ctx"][0].cpu().numpy()
    print(f"    C[CLS] 在第 H{head_idx} 头的 L2 范数 = {np.linalg.norm(ctx[head_idx, 0]):.3f}")
    print(f"    随后 12 个头拼回 768 维：{shape(tr['ctx_cat'])}（原本每个头只看 64 维的子空间）")

    # ---------- [7] 投影 + 残差 + LN ----------
    hr("[7] 输出投影 W_O + 残差 + LayerNorm")
    print(f"    W_O · C   → {shape(tr['attn_out'])}")
    print(f"    + X_l（残差）→ LayerNorm → {shape(tr['sa_out'])}")
    m = tr["metrics"]
    ok = "✓" if m["attn_weights_max_abs_diff"] < 1e-5 else "✗"
    ok2 = "✓" if m["residual_ln_max_abs_diff"] < 1e-5 else "✗"
    same = "（逐位相同：同一套浮点运算顺序）" if max(
        m["attn_weights_max_abs_diff"], m["residual_ln_max_abs_diff"]) == 0 else ""
    print(f"    校验 {ok} 手工算出的注意力权重 vs 模型返回的 attentions："
          f"最大误差 {m['attn_weights_max_abs_diff']:.2e}{same}")
    print(f"    校验 {ok2} 手工算出的 残差+LN vs 模型内部 sa_layer_norm 输出："
          f"最大误差 {m['residual_ln_max_abs_diff']:.2e}{same}")
    print("    → 到这里，一个 Transformer block 的注意力部分就从输入一路复现到了输出。")

    # ---------- [8] 跨层 ----------
    hr("[8] 跨层：6 个 block 各算一遍，注意力不共享")
    print(f"    总注意力张量：{attn.shape}（L × H × T × T = 6 × 12 × {t} × {t}）")
    print("    各层 [CLS] 行（多头平均后）最关注的 token：")
    for l in range(attn.shape[0]):
        r = attn[l].mean(axis=0)[0]
        a = pick_focus_token(r, t)
        e = head_entropy(attn[l])
        print(f"    L{l}: 峰值 token = {tokens[a]:<14s} {r[a] * 100:5.1f}%   "
              f"头间熵 平均 {e.mean():.2f} / 最尖 H{e.argmin()}({e.min():.2f}) / 最平 H{e.argmax()}({e.max():.2f})")

    # ---------- [9] 词级归因 ----------
    hr("[9] 汇总成人类能读的解释：词级重要性")
    last_row = attn[-1].mean(axis=0)[0]
    roll = attention_rollout(attn)[0]
    words, s_last = merge_subwords(tokens, last_row)
    _, s_roll = merge_subwords(tokens, roll)

    print(f"    方案 A  最后一层 L{attn.shape[0] - 1} 多头平均 + subword 合并")
    for i in np.argsort(-s_last)[:5]:
        print(f"        {words[i]:<16s} {s_last[i]:.3f}")
    print("    方案 B  attention rollout：把 6 层的注意力连乘，看信息如何一路流到 [CLS]")
    for i in np.argsort(-s_roll)[:5]:
        print(f"        {words[i]:<16s} {s_roll[i]:.3f}")
    print("\n    预测：{}  置信度 {:.3f}".format(tr["pred_label"], tr["confidence"]))
    print("    高亮文本（红 = 权重高）：")
    print_highlight_text(words, s_roll)

    # ---------- 出图 ----------
    plot_mechanism(
        tokens, s_all[head_idx], w_all[head_idx],
        title=f"单头注意力拆解：第 L{tr['layer']} 层 · H{head_idx} 头（[CLS] 最关注 {tokens[head_top]!r}）",
    )
    plot_heads_grid(attn, tokens)
    plot_layer_evolution(attn, tokens)
    plot_word_importance(
        words,
        {
            f"A：最后一层 L{attn.shape[0] - 1}": s_last,
            "B：attention rollout": s_roll,
        },
    )
    plot_heatmap(words, s_last)      # 旧版单行图，数值等于 05 的 A 行，方便和之前的结果对照
    print()


def main():
    print("=== Sentiment Analysis + XAI：注意力机制完整流程 ===")
    plot_pipeline()
    print("Loading model...")
    model, tokenizer = load_model()
    print("Model loaded. 直接回车跳过；输入 quit 退出。\n")

    while True:
        try:
            text = input("Please input your review: ").strip()
        except EOFError:
            break
        if text.lower() == "quit":
            break
        if not text:
            text = "The cake tastes great but it is too expensive"
            print(f"(使用示例句子：{text})")
        try:
            explain_once(model, tokenizer, text)
        except ValueError as e:
            print(f"[输入提示] {e}\n")


if __name__ == "__main__":
    main()
