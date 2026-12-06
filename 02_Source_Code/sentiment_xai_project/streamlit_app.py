"""Streamlit 版：基于 SentimentXAIPipeline 的 4 页签交互看板。

启动方式（项目目录下）：
    streamlit run streamlit_app.py
"""

import numpy as np
import streamlit as st

from utils.attention_trace import AttentionTracer
from utils.pipeline import SentimentXAIPipeline

st.set_page_config(page_title="Sentiment XAI · Attention Pipeline", layout="wide")


@st.cache_resource(show_spinner=False)
def get_pipeline() -> SentimentXAIPipeline:
    pipe = SentimentXAIPipeline()
    pipe.ensure_ready()
    return pipe


@st.cache_data(show_spinner=False)
def pipeline_fig() -> bytes:
    return get_pipeline().visualizer.plot_pipeline(save_path=None)


@st.cache_data(show_spinner=False)
def analyze(text: str):
    """一次前向算完所有层与 A/B/C 三种归因，并在内存中生成 PNG 字节流。"""
    pipe = get_pipeline()
    res = pipe.analyze(text)
    tr = res.trace
    last = tr.last_layer
    viz = pipe.visualizer
    tokens = tr.tokens
    attn = tr.attn_layers

    raw_all = {l: tr.get_layer(l).raw_scores[0].cpu().numpy() for l in range(tr.n_layers)}
    s_all = {l: tr.get_layer(l).scores[0].cpu().numpy() for l in range(tr.n_layers)}
    w_all = {l: tr.get_layer(l).weights[0].cpu().numpy() for l in range(tr.n_layers)}
    metrics_by_layer = {l: tr.get_layer(l).metrics.to_dict() for l in range(tr.n_layers)}

    head_idx, head_top = res.example_head, res.head_top_idx

    fig_head = viz.plot_mechanism(
        tokens,
        s_all[tr.n_layers - 1][head_idx],
        w_all[tr.n_layers - 1][head_idx],
        title=f"单头注意力拆解：第 L{tr.n_layers - 1} 层 · H{head_idx} 头（[CLS] 最关注 {tokens[head_top]!r}）",
        save_path=None,
    )
    fig_heads = viz.plot_heads_grid(attn, tokens, save_path=None)
    fig_layers = viz.plot_layer_evolution(attn, tokens, save_path=None)
    fig_words = viz.plot_word_importance(
        res.words,
        SentimentXAIPipeline.word_importance_score_dict(res),
        save_path=None,
    )

    occ = res.occlusion_attr
    grad = res.grad_input_attr
    faith = {
        k: {
            "name": a.name,
            "comprehensiveness": a.comprehensiveness,
            "sufficiency": a.sufficiency,
            "top_k_words": a.top_k_words,
        }
        for k, a in res.attributions.items()
    }

    return {
        "tokens": tokens,
        "attn": attn,
        "raw_all": raw_all,
        "s_all": s_all,
        "w_all": w_all,
        "n_layers": tr.n_layers,
        "dim": tr.dim,
        "n_heads": tr.n_heads,
        "head_dim": tr.head_dim,
        "label": tr.pred_label,
        "confidence": tr.confidence,
        "head_idx": head_idx,
        "metrics": last.metrics.to_dict(),
        "metrics_by_layer": metrics_by_layer,
        "shapes": {
            "q": tuple(last.q.shape),
            "qh": tuple(last.qh.shape),
            "scores": tuple(last.scores.shape),
            "ctx": tuple(last.ctx.shape),
            "out": tuple(last.attn_out.shape),
        },
        "words": res.words,
        "s_last": res.last_layer_attr.scores,
        "s_roll": res.rollout_attr.scores,
        "s_occ": occ.scores if occ is not None else np.array([]),
        "s_occ_delta": (
            occ.raw_scores
            if (occ is not None and occ.raw_scores is not None)
            else np.array([])
        ),
        "s_grad": grad.scores if grad is not None else np.array([]),
        "s_grad_raw": (
            grad.raw_scores
            if (grad is not None and grad.raw_scores is not None)
            else np.array([])
        ),
        "faithfulness": faith,
        "warnings": list(tr.warnings),
        "figs": [fig_head, fig_heads, fig_layers, fig_words],
    }


pipe = get_pipeline()

st.title("NLP XAI：Sentiment Analysis + 注意力机制完整流程")
st.caption("DistilBERT · 6 层 · 12 头 · OOP 架构（AttentionTracer + BaseAttributor A/B/C 多态归因）")

text_input = st.text_area(
    "Input your review:",
    value="The cake tastes great but it is too expensive",
    height=80,
)
run_btn = st.button("Run Analysis", type="primary")

if run_btn:
    if not text_input.strip():
        st.warning("请输入一段英文评论文本后再运行。")
    else:
        with st.spinner("拆解 6 层注意力与因果遮蔽归因中…"):
            try:
                st.session_state["res"] = analyze(text_input.strip())
            except ValueError as e:
                st.error(str(e))

res = st.session_state.get("res")

st.subheader("机制总览")
st.image(pipeline_fig(), caption="一次前向里发生的全部步骤（红框为代码里手工复现并逐项校验的部分）")

if not res:
    st.info("输入一句话，点 Run Analysis。")
    st.stop()

for warn in res.get("warnings", []):
    st.warning(warn)

tokens = res["tokens"]
n_layers, n_heads = res["n_layers"], res["n_heads"]

st.markdown(f"### 预测：{res['label']}　置信度 {res['confidence']:.3f}")
hl_mode = st.radio(
    "词级高亮依据：",
    ["C：因果遮蔽 (Occlusion)", "D：梯度×输入 (Grad×Input)", "B：attention rollout", "A：最后一层注意力"],
    horizontal=True,
)
if hl_mode.startswith("C") and len(res["s_occ"]) == len(res["words"]):
    hl_scores = res["s_occ"]
elif hl_mode.startswith("D") and len(res["s_grad"]) == len(res["words"]):
    hl_scores = res["s_grad"]
elif hl_mode.startswith("A"):
    hl_scores = res["s_last"]
else:
    hl_scores = res["s_roll"]

st.markdown(
    "　".join(
        f"<span style='background-color:rgba(220,38,38,{float(s):.2f});padding:2px 4px;"
        f"border-radius:3px;color:{'white' if s > 0.6 else '#111'}'>{w}</span>"
        for w, s in zip(res["words"], hl_scores)
    ),
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(["① 张量流程", "② 单头拆解", "③ 多头全景", "④ 词级归因与忠实度"])

with tab1:
    st.markdown(
        f"**分词结果（T = {len(tokens)}）**：" + "　".join(f"`{i}:{t}`" for i, t in enumerate(tokens))
    )
    rows = [
        {"步骤": "1. 嵌入", "张量": "X_l",
         "形状": f"1 × {len(tokens)} × {res['dim']}", "说明": "词嵌入 + 位置嵌入"},
        {"步骤": "2. 线性投影", "张量": "Q / K / V", "形状": "×".join(map(str, res["shapes"]["q"])),
         "说明": "三个独立的 768→768 矩阵"},
        {"步骤": "3. 拆多头", "张量": "Q_h / K_h / V_h", "形状": "×".join(map(str, res["shapes"]["qh"])),
         "说明": f"H = {res['n_heads']}，d_k = {res['head_dim']}"},
        {"步骤": "4. 打分与缩放", "张量": "S = Q·K^T / √d_k", "形状": "×".join(map(str, res["shapes"]["scores"])),
         "说明": "原始内积 Q·K^T 除以 √d_k 后送入 softmax"},
        {"步骤": "5. softmax", "张量": "A", "形状": "×".join(map(str, res["shapes"]["scores"])),
         "说明": "按最后一维归一化，每行和 = 1"},
        {"步骤": "6. 加权求和", "张量": "C = A·V", "形状": "×".join(map(str, res["shapes"]["ctx"])),
         "说明": "上下文向量，凸组合"},
        {"步骤": "7. 输出投影", "张量": "W_O·C", "形状": "×".join(map(str, res["shapes"]["out"])),
         "说明": "拼头后回到 768 维"},
        {"步骤": "8. 残差 + LN", "张量": "sa_output", "形状": "×".join(map(str, res["shapes"]["out"])),
         "说明": "X_l + W_O·C 再过 LayerNorm"},
    ]
    st.dataframe(rows, hide_index=True, width="stretch")

    m = res["metrics"]
    st.success(
        f"数值校验（L{n_layers - 1}）：注意力权重最大误差 {m['attn_weights_max_abs_diff']:.2e}，"
        f"残差+LN 最大误差 {m['residual_ln_max_abs_diff']:.2e}（0 表示逐位相同）"
    )
    st.caption(
        f"每行 softmax 求和范围 {m['row_sum_min']:.4f} ~ {m['row_sum_max']:.4f}"
    )

with tab2:
    c1, c2 = st.columns(2)
    layer = c1.selectbox("层（L）", list(range(n_layers)), index=n_layers - 1)
    head = c2.selectbox("头（H）", list(range(n_heads)), index=int(res["head_idx"]))

    raw_scores = res["raw_all"][layer][head]
    scores = res["s_all"][layer][head]
    weights = res["w_all"][layer][head]
    fig_interactive = pipe.visualizer.plot_mechanism(
        tokens,
        scores,
        weights,
        title=f"第 L{layer} 层 · H{head} 头：缩放后打分 S → softmax 权重 A",
        save_path=None,
    )
    st.image(fig_interactive)

    ent = float(AttentionTracer.compute_head_entropy(weights)[0])
    peak = tokens[int(np.argmax(weights[0]))]
    lm = res["metrics_by_layer"][layer]
    st.metric("该头归一化熵（0 集中 / 1 平均）", f"{ent:.3f}")
    st.write(f"[CLS] 这一行最关注：**{peak}**（{weights[0].max() * 100:.1f}%）")
    st.caption(
        f"未缩放打分 Q·K^T 范围 {raw_scores.min():.2f} ~ {raw_scores.max():.2f}；"
        f"除以 √{res['head_dim']} = {res['head_dim'] ** 0.5:.1f} 后范围 "
        f"{scores.min():.2f} ~ {scores.max():.2f}；"
        f"L{layer} 校验误差：权重 {lm['attn_weights_max_abs_diff']:.2e} / 残差+LN {lm['residual_ln_max_abs_diff']:.2e}"
    )

with tab3:
    st.image(res["figs"][1], caption="6 层 × 12 头；行 = query，列 = key，每格按自身最大值归一化")
    st.image(res["figs"][2], caption="[CLS] 的注意力（多头平均）随层数演化")

with tab4:
    st.image(res["figs"][3], caption="A = 最后一层多头平均；B = attention rollout；C = 因果遮蔽 (Occlusion)")

    faith = res.get("faithfulness", {})
    if faith:
        cols = st.columns(len(faith))
        for col, item in zip(cols, faith.values()):
            comp = item["comprehensiveness"]
            kw = ", ".join(item["top_k_words"])
            col.metric(
                label=f"{item['name']} · 忠实度 ΔP",
                value=f"{comp:+.4f}" if comp is not None else "—",
                delta=f"删去 [{kw}]",
                delta_color="off",
            )

    table_data = {
        "word": res["words"],
        f"A：最后一层 L{n_layers - 1}": np.round(res["s_last"], 3),
        "B：attention rollout": np.round(res["s_roll"], 3),
    }
    if len(res["s_occ"]) == len(res["words"]):
        table_data["C：因果遮蔽 (归一化)"] = np.round(res["s_occ"], 3)
        table_data["C：删词置信度变化 ΔP"] = np.round(res["s_occ_delta"], 4)
    if len(res["s_grad"]) == len(res["words"]):
        table_data["D：梯度×输入 (归一化)"] = np.round(res["s_grad"], 3)
    st.dataframe(table_data, hide_index=True, width="stretch")
    st.info(
        "对比 A/B（纯注意力）与 C（因果遮蔽 Occlusion）可见：rollout 常把高权重分摊给虚词（如 the），"
        "而删去虚词几乎不改变预测概率（ΔP ≈ 0），这从实验上直接印证了「注意力 ≠ 因果解释」。"
    )
