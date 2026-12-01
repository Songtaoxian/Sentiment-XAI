"""Streamlit 版：用 5 个页签把注意力机制的完整流程看完。

启动方式（项目目录下）：
    streamlit run streamlit_app.py
"""

import numpy as np
import streamlit as st

from utils.model_loader import load_model
from utils.attention_trace import (
    trace_layer,
    attention_rollout,
    head_entropy,
    pick_peaked_head,
)
from utils.explain import merge_subwords
from utils.visualizer import (
    plot_pipeline,
    plot_mechanism,
    plot_heads_grid,
    plot_layer_evolution,
    plot_word_importance,
)

st.set_page_config(page_title="Sentiment XAI · Attention Pipeline", layout="wide")


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def pipeline_fig():
    path = "output/01_pipeline.png"
    plot_pipeline(path)
    return path


@st.cache_data(show_spinner=False)
def analyze(text):
    """一次算完所有层，并把四张图落盘，返回后续要用的数值。"""
    model, tokenizer = get_model()
    n_layers = model.config.n_layers
    dim = model.config.dim
    traces = {l: trace_layer(model, tokenizer, text, layer=l) for l in range(n_layers)}
    tr = traces[n_layers - 1]
    tokens = tr["tokens"]
    attn = tr["attn_layers"]
    t = len(tokens)

    s_all = {l: traces[l]["scores"][0].cpu().numpy() for l in range(n_layers)}
    w_all = {l: traces[l]["weights"][0].cpu().numpy() for l in range(n_layers)}

    head_idx, head_top = pick_peaked_head(w_all[n_layers - 1])

    last_row = attn[-1].mean(axis=0)[0]
    roll = attention_rollout(attn)[0]
    words, s_last = merge_subwords(tokens, last_row)
    _, s_roll = merge_subwords(tokens, roll)

    p_head = "output/02_mechanism.png"
    plot_mechanism(
        tokens, s_all[n_layers - 1][head_idx], w_all[n_layers - 1][head_idx],
        title=f"单头注意力拆解：第 L{n_layers - 1} 层 · H{head_idx} 头（[CLS] 最关注 {tokens[head_top]!r}）",
        save_path=p_head,
    )
    p_heads = "output/03_heads_grid.png"
    plot_heads_grid(attn, tokens, save_path=p_heads)
    p_layers = "output/04_layer_evolution.png"
    plot_layer_evolution(attn, tokens, save_path=p_layers)
    p_words = "output/05_word_importance.png"
    plot_word_importance(
        words,
        {f"A：最后一层 L{n_layers - 1}": s_last, "B：attention rollout": s_roll},
        save_path=p_words,
    )

    return {
        "tokens": tokens,
        "attn": attn,
        "s_all": s_all,
        "w_all": w_all,
        "n_layers": n_layers,
        "dim": dim,
        "n_heads": tr["n_heads"],
        "head_dim": tr["head_dim"],
        "label": tr["pred_label"],
        "confidence": tr["confidence"],
        "head_idx": head_idx,
        "metrics": tr["metrics"],
        "shapes": {
            "q": tuple(tr["q"].shape),
            "qh": tuple(tr["qh"].shape),
            "scores": tuple(tr["scores"].shape),
            "ctx": tuple(tr["ctx"].shape),
            "out": tuple(tr["attn_out"].shape),
        },
        "words": words,
        "s_last": s_last,
        "s_roll": s_roll,
        "figs": [p_head, p_heads, p_layers, p_words],
    }


model, tokenizer = get_model()

st.title("NLP XAI：Sentiment Analysis + 注意力机制完整流程")
st.caption("DistilBERT · 6 层 · 12 头 · 每一步都打印形状并与模型内部数值对齐")

text_input = st.text_area(
    "Input your review:",
    value="The cake tastes great but it is too expensive",
    height=80,
)
run_btn = st.button("Run Analysis", type="primary")

if run_btn and text_input.strip():
    with st.spinner("拆解 6 层注意力中…"):
        st.session_state["res"] = analyze(text_input.strip())

res = st.session_state.get("res")

st.subheader("机制总览")
st.image(pipeline_fig(), caption="一次前向里发生的全部步骤（红框为代码里手工复现并逐项校验的部分）")

if not res:
    st.info("输入一句话，点 Run Analysis。")
    st.stop()

tokens = res["tokens"]
n_layers, n_heads = res["n_layers"], res["n_heads"]

st.markdown(f"### 预测：{res['label']}　置信度 {res['confidence']:.3f}")
st.markdown(
    "　".join(
        f"<span style='background-color:rgba(220,38,38,{s:.2f});padding:2px 4px;"
        f"border-radius:3px;color:{'white' if s > 0.6 else '#111'}'>{w}</span>"
        for w, s in zip(res["words"], res["s_roll"])
    ),
    unsafe_allow_html=True,
)
st.caption("高亮 = attention rollout 的词级权重（越红越重），与命令行版一致")

tab1, tab2, tab3, tab4 = st.tabs(["① 张量流程", "② 单头拆解", "③ 多头全景", "④ 词级归因"])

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
        {"步骤": "4. 打分", "张量": "S", "形状": "×".join(map(str, res["shapes"]["scores"])),
         "说明": "Q·K^T / √d_k，每个头一个 T×T"},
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
        f"数值校验：注意力权重最大误差 {m['attn_weights_max_abs_diff']:.2e}，"
        f"残差+LN 最大误差 {m['residual_ln_max_abs_diff']:.2e}（0 表示逐位相同）"
    )
    st.caption("每行 softmax 求和范围 "
               f"{m['row_sum_min']:.4f} ~ {m['row_sum_max']:.4f}")

with tab2:
    c1, c2 = st.columns(2)
    layer = c1.selectbox("层（L）", list(range(n_layers)), index=n_layers - 1)
    head = c2.selectbox("头（H）", list(range(n_heads)), index=int(res["head_idx"]))

    scores = res["s_all"][layer][head]
    weights = res["w_all"][layer][head]
    path = "output/02_mechanism_interactive.png"
    plot_mechanism(tokens, scores, weights,
                   title=f"第 L{layer} 层 · H{head} 头：原始打分 → softmax",
                   save_path=path)
    st.image(path)

    ent = float(head_entropy(weights)[0])
    peak = tokens[int(np.argmax(weights[0]))]
    st.metric("该头归一化熵（0 集中 / 1 平均）", f"{ent:.3f}")
    st.write(f"[CLS] 这一行最关注：**{peak}**（{weights[0].max() * 100:.1f}%）")
    st.caption(f"原始打分范围 {scores.min():.2f} ~ {scores.max():.2f}；"
               f"除以 √{res['head_dim']} = {res['head_dim'] ** 0.5:.1f} 之后再 softmax")

with tab3:
    st.image(res["figs"][1], caption="6 层 × 12 头；行 = query，列 = key，每格按自身最大值归一化")
    st.image(res["figs"][2], caption="[CLS] 的注意力（多头平均）随层数演化")

with tab4:
    st.image(res["figs"][3], caption="A = 最后一层多头平均；B = attention rollout（跨层连乘）")
    st.dataframe(
        {
            "word": res["words"],
            f"A：最后一层 L{n_layers - 1}": np.round(res["s_last"], 3),
            "B：attention rollout": np.round(res["s_roll"], 3),
        },
        hide_index=True, width="stretch",
    )
    st.info("rollout 把权重摊到虚词上（如 the），说明它更平滑，但不等于更可信——"
            "这也是注意力类解释被批评的地方。")
