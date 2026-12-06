"""Sentiment Analysis + XAI：命令行交互入口（基于 SentimentXAIPipeline）。

一次运行会打印 10 个阶段的中间结果，并导出 5 张图到 output/：
    [0] 分词          [1] 词嵌入 + 位置嵌入
    [2] Q / K / V     [3] 打分 Q·Kᵀ        [4] 缩放 ÷√d_k
    [5] softmax       [6] 加权求和 A·V      [7] 输出投影 + 残差 + LN（含校验）
    [8] 6 层演化      [9] 词级归因（最后一层 vs attention rollout vs 因果遮蔽）
"""

import numpy as np

from utils.attention_trace import AttentionTracer, pick_focus_token
from utils.model_loader import SentimentModelManager
from utils.pipeline import SentimentXAIPipeline


def hr(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def shape(t) -> str:
    return "×".join(str(s) for s in tuple(t.shape))


class SentimentCLIRunner:
    """封装命令行 10 阶段拆解打印、出图与交互循环。"""

    DEFAULT_TEXT = "The cake tastes great but it is too expensive"

    def __init__(self, pipeline: SentimentXAIPipeline = None) -> None:
        self.pipeline = pipeline or SentimentXAIPipeline()

    def explain_once(self, text: str) -> None:
        res = self.pipeline.analyze(text)
        tr = res.trace
        last = tr.last_layer
        tokens = tr.tokens
        t = tr.seq_len
        heads, dk = tr.n_heads, tr.head_dim
        attn = tr.attn_layers
        head_idx, head_top = res.example_head, res.head_top_idx

        # ---------- 预警（如中文/生僻输入高 [UNK]） ----------
        for w in tr.warnings:
            print(f"\n[警告] {w}")

        # ---------- [0] 分词 ----------
        hr(f"[0] 分词：{text}")
        print(f"    切出来的 subword 序列（T = {t}）：")
        print("    " + "  ".join(f"{i}:{tok}" for i, tok in enumerate(tokens)))
        print("    注意 ## 前缀 = 一个词的后续片段，后面会被合并回原词。")

        # ---------- [1] 嵌入 ----------
        hr("[1] 词嵌入 + 位置嵌入")
        h0 = tr.h0
        print(f"    词嵌入   word_emb   : [T,{tr.dim}]  -> 送入 block 前是 {shape(h0)}")
        print(f"    位置嵌入 pos_emb    : [{tr.pos_rows},{tr.dim}]，第 i 行只由位置 i 决定")
        print(
            "    两者相加后 X_l 的 L2 范数（前 4 个位置）："
            f"{[round(float(h0[0, i].norm()), 2) for i in range(min(4, t))]}"
        )
        print("    → 同一个词放在不同位置，输入向量不同；这是注意力本身无法提供顺序信息、")
        print("      必须靠位置编码补上的原因。")

        # ---------- [2] Q / K / V ----------
        hr("[2] 线性投影：把 X_l 变成 Query / Key / Value")
        print(f"    Q = X_l · W_Q  → {shape(last.q)}   拆头后 {shape(last.qh)}")
        print(f"    K = X_l · W_K  → {shape(last.k)}   拆头后 {shape(last.kh)}")
        print(f"    V = X_l · W_V  → {shape(last.v)}   拆头后 {shape(last.vh)}")
        print(f"    H = {heads} 个头，每头 d_k = {dk}（{tr.dim} = {heads} × {dk}）")

        focus = tr.focus_token_idx
        q_cls = last.qh[0, head_idx, 0]
        k_focus = last.kh[0, head_idx, focus]
        raw_dot = q_cls @ k_focus
        print(
            f"    例：第 H{head_idx} 头里，Q[CLS] 与 K[{tokens[focus]!r}] 的原始内积 = {raw_dot.item():.3f}"
            f"（除以 √{dk} 后 = {raw_dot.item() / (dk ** 0.5):+.3f}）"
        )
        print("    → 内积越大，说明「这个 key 提供的信息」和「[CLS] 这个 query 想找的东西」越对得上。")

        # ---------- [3] 打分（未缩放） ----------
        hr("[3] 打分矩阵 S_raw = Q · Kᵀ（未缩放）")
        raw_all = last.raw_scores[0].cpu().numpy()
        s_all = last.scores[0].cpu().numpy()
        print(f"    形状：{raw_all.shape}（{heads} 个独立的 T×T 矩阵，每个头一份）")
        print(f"    数值范围：{raw_all.min():.2f} ~ {raw_all.max():.2f}")
        raw_row = raw_all[head_idx, 0]
        for i in np.argsort(-raw_row)[:5]:
            print(f"        {tokens[i]:>12s}  {raw_row[i]:+.3f}")

        # ---------- [4] 缩放 ----------
        hr(f"[4] 缩放：S = S_raw / √d_k（√{dk} = {dk ** 0.5:.1f}）")
        scaled_row = s_all[head_idx, 0]
        print(
            f"    缩放前（Q·Kᵀ）这一行的标准差 = {raw_row.std():.3f}，"
            f"缩放后（÷√{dk}） = {scaled_row.std():.3f}"
        )
        print(f"    缩放后范围：{s_all.min():.2f} ~ {s_all.max():.2f}")
        print("    为什么要缩放：d_k 越大，内积的方差越大，softmax 会被推成近似 one-hot，")
        print("    梯度几乎消失。除以 √d_k 把方差拉回 1 附近，注意力才不会退化。")

        # ---------- [5] softmax ----------
        hr("[5] softmax(dim = -1)：打分 → 权重")
        w_all = last.weights[0].cpu().numpy()
        print(f"    形状 {w_all.shape}；每行求和 = {w_all.sum(-1).min():.4f} ~ {w_all.sum(-1).max():.4f}")
        prow = w_all[head_idx, 0]
        print(f"    H{head_idx} 里 [CLS] 这一行 softmax 后（前 5）：")
        for i in np.argsort(-prow)[:5]:
            key = tokens[i]
            note = "  ← [CLS] 自己" if i == 0 else ("  ← [SEP]" if i == t - 1 else "")
            print(f"        {key:>12s}  {prow[i] * 100:5.1f}%{note}")
        ent = float(AttentionTracer.compute_head_entropy(w_all[head_idx])[0])
        print(f"    该头平均归一化熵 = {ent:.3f}（0 = 只看一个词，1 = 完全平均看所有词）")

        # ---------- [6] 加权求和 ----------
        hr("[6] 加权求和 C = A · V")
        print(f"    A[{shape(last.weights)}] × V[{shape(last.vh)}] → C {shape(last.ctx)}")
        print("    每一行是一个凸组合：新向量 = 所有位置 V 向量按注意力比例混合。")
        ctx = last.ctx[0].cpu().numpy()
        print(f"    C[CLS] 在第 H{head_idx} 头的 L2 范数 = {np.linalg.norm(ctx[head_idx, 0]):.3f}")
        print(f"    随后 {heads} 个头拼回 {tr.dim} 维：{shape(last.ctx_cat)}（原本每个头只看 {dk} 维的子空间）")

        # ---------- [7] 投影 + 残差 + LN ----------
        hr("[7] 输出投影 W_O + 残差 + LayerNorm")
        print(f"    W_O · C   → {shape(last.attn_out)}")
        print(f"    + X_l（残差）→ LayerNorm → {shape(last.sa_out)}")
        m = last.metrics
        ok = "✓" if m.attn_weights_max_abs_diff < 1e-5 else "✗"
        ok2 = "✓" if m.residual_ln_max_abs_diff < 1e-5 else "✗"
        same = "（逐位相同：同一套浮点运算顺序）" if m.is_bitwise_exact() else ""
        print(
            f"    校验 {ok} 手工算出的注意力权重 vs 模型返回的 attentions："
            f"最大误差 {m.attn_weights_max_abs_diff:.2e}{same}"
        )
        print(
            f"    校验 {ok2} 手工算出的 残差+LN vs 模型内部 sa_layer_norm 输出："
            f"最大误差 {m.residual_ln_max_abs_diff:.2e}{same}"
        )
        print("    → 到这里，一个 Transformer block 的注意力部分就从输入一路复现到了输出。")

        # ---------- [8] 跨层 ----------
        hr(f"[8] 跨层：{tr.n_layers} 个 block 各算一遍，注意力不共享")
        print(f"    总注意力张量：{attn.shape}（L × H × T × T = {tr.n_layers} × {heads} × {t} × {t}）")
        print("    各层 [CLS] 行（多头平均后）最关注的 token：")
        for l_idx in range(tr.n_layers):
            r = attn[l_idx].mean(axis=0)[0]
            a = pick_focus_token(r, t)
            e = AttentionTracer.compute_head_entropy(attn[l_idx])
            print(
                f"    L{l_idx}: 峰值 token = {tokens[a]:<14s} {r[a] * 100:5.1f}%   "
                f"头间熵 平均 {e.mean():.2f} / 最尖 H{e.argmin()}({e.min():.2f}) / 最平 H{e.argmax()}({e.max():.2f})"
            )

        # ---------- [9] 词级归因（A/B/C/D 四流派对比 + 忠实度检验） ----------
        hr("[9] 汇总成人类能读的解释：词级重要性（注意力 vs 因果遮蔽 vs 梯度×输入）")
        words = res.words
        s_last = res.last_layer_attr.scores
        s_roll = res.rollout_attr.scores
        occ = res.occlusion_attr
        grad = res.grad_input_attr

        print(f"    方案 A  最后一层 L{tr.n_layers - 1} 多头平均 + subword 合并")
        for i in np.argsort(-s_last)[:5]:
            print(f"        {words[i]:<16s} {s_last[i]:.3f}")
        print("    方案 B  attention rollout：跨 6 层连乘，观察信息如何流向 [CLS]")
        for i in np.argsort(-s_roll)[:5]:
            print(f"        {words[i]:<16s} {s_roll[i]:.3f}")
        if occ is not None and occ.raw_scores is not None:
            print("    方案 C  因果遮蔽 (Occlusion)：遮蔽该词后目标类置信度变化 ΔP（正=支持当前预测，负=反向拉扯）")
            for i in np.argsort(-occ.raw_scores)[:5]:
                print(f"        {words[i]:<16s} {occ.scores[i]:.3f}  (ΔP = {occ.raw_scores[i]:+.4f})")
        if grad is not None and grad.raw_scores is not None:
            print("    方案 D  梯度×输入 (Grad×Input)：局部一阶灵敏度 ∂logit_y/∂e · e")
            for i in np.argsort(-grad.raw_scores)[:5]:
                print(f"        {words[i]:<16s} {grad.scores[i]:.3f}  (raw = {grad.raw_scores[i]:+.3f})")

        print("    忠实度检验（Comprehensiveness ↑ 越大越忠实 / Sufficiency ↓ 越小越充分）：")
        for attr in res.attributions.values():
            if attr.comprehensiveness is not None:
                kw = ", ".join(attr.top_k_words)
                suff_str = f"  Suff={attr.sufficiency:+.4f}" if attr.sufficiency is not None else ""
                print(f"        {attr.name:<26s} Top-k=[{kw}] → Comp={attr.comprehensiveness:+.4f}{suff_str}")

        print(f"\n    预测：{tr.pred_label}  置信度 {tr.confidence:.3f}")
        hl_scores = occ.scores if occ is not None else s_roll
        hl_label = "因果遮蔽 Occlusion" if occ is not None else "attention rollout"
        print(f"    高亮文本（{hl_label}，红 = 权重高）：")
        self.pipeline.visualizer.print_highlight_text(words, hl_scores)

        # ---------- 出图 ----------
        viz = self.pipeline.visualizer
        viz.plot_mechanism(
            tokens,
            s_all[head_idx],
            w_all[head_idx],
            title=f"单头注意力拆解：第 L{last.layer} 层 · H{head_idx} 头（[CLS] 最关注 {tokens[head_top]!r}）",
        )
        viz.plot_heads_grid(attn, tokens)
        viz.plot_layer_evolution(attn, tokens)
        viz.plot_word_importance(words, SentimentXAIPipeline.word_importance_score_dict(res))
        viz.plot_heatmap(words, s_last)
        print()

    def run_interactive(self) -> None:
        print("=== Sentiment Analysis + XAI：注意力机制完整流程 ===")
        self.pipeline.visualizer.plot_pipeline()
        print("Loading model...")
        self.pipeline.ensure_ready()
        print("Model loaded. 直接回车跳过；输入 quit 退出。\n")

        while True:
            try:
                text = input("Please input your review: ").strip()
            except EOFError:
                break
            if text.lower() == "quit":
                break
            if not text:
                text = self.DEFAULT_TEXT
                print(f"(使用示例句子：{text})")
            try:
                self.explain_once(text)
            except ValueError as e:
                print(f"[输入提示] {e}\n")


def explain_once(model, tokenizer, text: str) -> None:
    """向后兼容函数接口。"""
    mgr = SentimentModelManager()
    mgr.set_loaded(model, tokenizer)
    SentimentCLIRunner(SentimentXAIPipeline(model_manager=mgr)).explain_once(text)


def main() -> None:
    SentimentCLIRunner().run_interactive()


if __name__ == "__main__":
    main()
