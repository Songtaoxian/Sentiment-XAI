"""可视化：从"注意力怎么算出来的"到"最后怎么解释预测"。

图目录：
    output/01_pipeline.png          机制流程图（一次前向里发生的全部步骤）
    output/02_mechanism.png         单个头的 缩放后打分 与 softmax 后权重 对照
    output/03_heads_grid.png        6 层 × 12 头的注意力矩阵全景（多头分工）
    output/04_layer_evolution.png   [CLS] 的注意力随层深如何演化（6 × T）
    output/05_word_importance.png   词级归因：最后一层 vs attention rollout
    output/heatmap.png              旧版单行词重要性热力图（保留兼容）

所有 plot_* 函数在传入 save_path=None 时直接返回 PNG 字节流，避免多会话并发写文件冲突。
"""

import io
import os

import matplotlib
matplotlib.use("Agg")          # 只存图，不弹窗；Streamlit 里同样适用
import matplotlib.pyplot as plt
import numpy as np


def _setup_font():
    """中文标签用的字体回退链。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _finalize_figure(fig, save_path, label, save_kwargs=None):
    """将图像保存至磁盘或返回内存 PNG bytes，并确保关闭 figure 释放内存。"""
    kwargs = {"dpi": 150}
    if save_kwargs:
        kwargs.update(save_kwargs)
    try:
        if save_path is None:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", **kwargs)
            return buf.getvalue()
        _ensure_dir(save_path)
        fig.savefig(save_path, **kwargs)
        print(f"[fig] {label} -> {save_path}")
        return save_path
    finally:
        plt.close(fig)


# ======================================================================
# 1. 机制流程图
# ======================================================================
def plot_pipeline(save_path="output/01_pipeline.png"):
    _setup_font()
    from matplotlib.patches import FancyBboxPatch, Rectangle

    fig, ax = plt.subplots(figsize=(15.5, 9))
    ax.set_xlim(0, 100)
    ax.set_ylim(-2.2, 56.25)
    ax.axis("off")

    blue_fc, blue_ec = "#e8f0fb", "#3b6ea5"
    red_fc, red_ec = "#fdecea", "#c0392b"
    gray_fc, gray_ec = "#f1f3f5", "#868e96"

    def box(x, y, w, h, text, fc=blue_fc, ec=blue_ec, fs=9.2):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=0.8",
            fc=fc, ec=ec, lw=1.2,
        ))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color="#12263a", linespacing=1.5)

    def arrow(x1, y1, x2, y2, color="#1f4e79"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color=color,
                                    shrinkA=1.5, shrinkB=1.5))

    # ---------------- 左列：单层内的注意力计算 ----------------
    box(4, 48.0, 42, 5.4, "1. 文本 → subword 序列\n[CLS] … [SEP]，共 T 个 token")
    box(4, 40.0, 42, 5.4, "2. 词嵌入 + 位置嵌入 → X_l\nT × 768（DistilBERT 隐层 768 维）")

    box(4, 31.6, 13, 5.0, "Q = X_l W_Q", fs=9.0)
    box(18.5, 31.6, 13, 5.0, "K = X_l W_K", fs=9.0)
    box(33, 31.6, 13, 5.0, "V = X_l W_V", fs=9.0)

    box(4, 23.6, 42, 5.4, "3. 拆多头：T×768 → H×T×64\nH = 12 个头，每头 d_k = 64")
    box(4, 16.0, 42, 5.4, "4. 打分与缩放 S = Q·K^T / √d_k\nH×T×T（每格 = 一个 query 对一个 key 的匹配度）")
    box(4, 8.5, 42, 5.4, "5. softmax(dim = -1) → A\nH×T×T，每一行加起来 = 1（注意力权重）")
    box(4, 1.0, 42, 5.4, "6. 加权求和 C = A·V → 拼头 → W_O\nH×T×64 → T×768（上下文向量）")

    # ---------------- 右列：层间传播与最终解释 ----------------
    box(54, 48.0, 42, 5.4, "7. 残差 + LayerNorm\nX_l + W_O·C → T×768", fc=red_fc, ec=red_ec)
    box(54, 40.0, 42, 5.4, "8. 前馈 FFN + LayerNorm → X_l+1\n（这两步才是「一层」的完整输出）", fc=red_fc, ec=red_ec)
    box(54, 32.0, 42, 5.4, "9. 1~8 在 6 层里重复\n注意力是逐层重新计算的，不是算一次")
    box(54, 24.0, 42, 5.4, "10. 取最后一层的 [CLS] 行\nA[-1, :, 0, :] → 12 × T（12 个头各一份）")
    box(54, 16.0, 42, 5.4, "11. 多头平均 + subword 合并 → 词级权重\n按最大值归一化到 0~1")
    box(54, 6.6, 42, 7.4, "12. 可视化\n文字高亮 / 单头矩阵 / 6×12 头网格\n跨层累积：attention rollout",
        fc=gray_fc, ec=gray_ec)

    # ---------------- 箭头 ----------------
    arrow(25, 48.0, 25, 45.6)
    arrow(25, 40.0, 10.5, 36.8)
    arrow(25, 40.0, 25, 36.8)
    arrow(25, 40.0, 39.5, 36.8)
    arrow(10.5, 31.6, 18.0, 29.2)
    arrow(25.0, 31.6, 25.0, 29.2)
    arrow(39.5, 31.6, 32.0, 29.2)
    arrow(25, 23.6, 25, 21.6)
    arrow(25, 16.0, 25, 14.1)
    arrow(25, 8.5, 25, 6.6)

    # 左列底部 → 右列顶部：折线连接
    ax.plot([46.6, 50.4], [3.7, 3.7], color="#1f4e79", lw=1.3)
    ax.plot([50.4, 50.4], [3.7, 50.6], color="#1f4e79", lw=1.3)
    arrow(50.4, 50.6, 54, 50.6)

    arrow(75, 48.0, 75, 45.6)
    arrow(75, 40.0, 75, 37.6)
    arrow(75, 32.0, 75, 29.6)
    arrow(75, 24.0, 75, 21.6)
    arrow(75, 16.0, 75, 14.1)

    # 手工复现区标记
    ax.add_patch(Rectangle((2.2, 0.2), 45.6, 29.2, fill=False, ec="#c0392b",
                           ls="--", lw=1.4))
    ax.text(2.6, -0.15, "手工复现区：3~7 全部数值与模型内部逐项对齐（误差 < 1e-6）",
            fontsize=9, color="#c0392b", va="top")

    ax.set_title("DistilBERT self-attention：一次前向里到底发生了什么",
                 fontsize=15, pad=10, color="#12263a")
    fig.tight_layout()
    return _finalize_figure(fig, save_path, "机制流程图")


# ======================================================================
# 2. 单个头：缩放后打分 vs softmax 后
# ======================================================================
def plot_mechanism(tokens, scores, weights, title, save_path="output/02_mechanism.png"):
    """scores / weights 都是 [T, T] 的单头矩阵（scores 为已缩放打分 Q·K^T / √d_k）。"""
    _setup_font()
    t = len(tokens)
    panel = max(4.2, 0.40 * t)
    fig, axes = plt.subplots(1, 2, figsize=(2 * (panel + 1.05) + 0.5, panel + 1.9))
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    vmax = float(np.abs(scores).max()) or 1.0
    im0 = axes[0].imshow(scores, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0].set_title("4. 缩放后打分  S = Q·K^T / √d_k\n（有正有负，送入 softmax 前的匹配度）", fontsize=10)
    fig.colorbar(im0, cax=make_axes_locatable(axes[0]).append_axes("right", size="4%", pad=0.12))

    im1 = axes[1].imshow(weights, cmap="Reds", vmin=0, vmax=1)
    axes[1].set_title("5. softmax 之后  A\n（同一行转成概率，每行和 = 1）", fontsize=10)
    fig.colorbar(im1, cax=make_axes_locatable(axes[1]).append_axes("right", size="4%", pad=0.12))

    for ax, mat, fmt in ((axes[0], scores, "{:.1f}"), (axes[1], weights, "{:.2f}")):
        ax.set_xticks(np.arange(t))
        ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(np.arange(t))
        ax.set_yticklabels(tokens, fontsize=8)
        ax.set_xlabel("key（被看的一方）", fontsize=9)
        ax.set_ylabel("query（去看的一方）", fontsize=9)
        if t <= 14:
            for i in range(t):
                for j in range(t):
                    val = mat[i, j]
                    light = abs(val) > (0.6 * vmax if ax is axes[0] else 0.6)
                    ax.text(j, i, fmt.format(val), ha="center", va="center",
                            fontsize=7.5, color="white" if light else "#333333")

    fig.suptitle(title, fontsize=12, y=1.02)
    fig.tight_layout()
    return _finalize_figure(
        fig, save_path, "单头打分/权重对照", save_kwargs={"bbox_inches": "tight"}
    )


# ======================================================================
# 3. 6 层 × 12 头全景
# ======================================================================
def plot_heads_grid(attn_layers, tokens, save_path="output/03_heads_grid.png"):
    """attn_layers: [L, H, T, T]。每格按自身最大值归一化，只比较"集中程度"。"""
    _setup_font()
    n_layers, n_heads, t, _ = attn_layers.shape
    fig, axes = plt.subplots(n_layers, n_heads,
                             figsize=(max(12, 1.25 * n_heads + 2), max(6, 1.25 * n_layers + 1.8)))
    axes = np.atleast_2d(axes)

    for l in range(n_layers):
        for h in range(n_heads):
            ax = axes[l, h]
            m = attn_layers[l, h]
            ax.imshow(m / (m.max() + 1e-12), cmap="Reds", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if l == 0:
                ax.set_title(f"H{h}", fontsize=8)
            if h == 0:
                ax.set_ylabel(f"L{l}", fontsize=9, rotation=0, labelpad=12, va="center")

    fig.subplots_adjust(top=0.86, bottom=0.10)
    fig.suptitle("6 层 × 12 头的注意力矩阵（行 = query，列 = key；每格按自身最大值归一化）\n"
                 "浅层多在对角线/近邻（看自己、看相邻词），深层出现明显的语义指向——「多头」的意义就在这里",
                 fontsize=11.5)
    fig.text(0.5, 0.025, "列（key）从左到右：" + " | ".join(tokens),
             ha="center", fontsize=8.5, color="#333333")
    return _finalize_figure(
        fig,
        save_path,
        "多头全景",
        save_kwargs={"bbox_inches": "tight", "pad_inches": 0.25},
    )


# ======================================================================
# 4. [CLS] 注意力随层演化
# ======================================================================
def plot_layer_evolution(attn_layers, tokens, save_path="output/04_layer_evolution.png"):
    """把每层所有头平均后取 [CLS] 行，得到 [L, T] 的演化图。"""
    _setup_font()
    n_layers, _, t, _ = attn_layers.shape
    cls_rows = attn_layers.mean(axis=1)[:, 0, :]          # [L, T]

    fig, ax = plt.subplots(figsize=(max(10, 0.75 * t + 4), max(3.6, 0.45 * n_layers + 2.2)))
    vmax = float(cls_rows.max()) or 1.0
    im = ax.imshow(cls_rows, cmap="YlGnBu", aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(np.arange(t))
    ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(np.arange(n_layers))
    ax.set_yticklabels([f"L{l}" for l in range(n_layers)], fontsize=9)
    ax.set_title("[CLS] 的注意力（多头平均）随层数演化\n"
                 "浅层主要看自己 / [SEP]，深层转向实词——注意力是逐层重算出来的", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8, label="attention weight")
    if t <= 16:
        for i in range(n_layers):
            for j in range(t):
                v = cls_rows[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.55 * vmax else "#222222")
    fig.tight_layout()
    return _finalize_figure(fig, save_path, "层间演化")


# ======================================================================
# 5. 词级归因：最后一层 vs rollout
# ======================================================================
def plot_word_importance(words, score_dict, save_path="output/05_word_importance.png"):
    """score_dict: {方法名: [每词分数]}，画成多行热力图。"""
    _setup_font()
    if not words:
        return b"" if save_path is None else save_path
    names = list(score_dict.keys())
    mat = np.array([score_dict[n] for n in names], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(max(8, 0.85 * len(words) + 3.5), max(3.2, 0.9 * len(names) + 2)))
    vmax = max(1.0, float(mat.max()))
    im = ax.imshow(mat, cmap="Reds", aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(np.arange(len(words)))
    ax.set_xticklabels(words, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_title("词级重要性（分数已按最大值归一化到 0~1）\n"
                 "rollout 更平滑，会把权重摊给虚词——更平滑不等于更可信", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8)
    for i in range(len(names)):
        for j in range(len(words)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.6 * vmax else "#222222")
    fig.tight_layout()
    return _finalize_figure(fig, save_path, "词级归因对比")


# ======================================================================
# 旧接口：单行热力图 + 终端高亮（保留兼容）
# ======================================================================
def print_highlight_text(words, scores):
    """终端彩色打印，分数越高越红"""
    from colorama import Fore, init
    init(autoreset=True)
    for w, s in zip(words, scores):
        if s > 0.7:
            color = Fore.RED
        elif s > 0.4:
            color = Fore.YELLOW
        else:
            color = Fore.GREEN
        print(f"{color}{w}", end=" ")
    print("\n")


def plot_heatmap(words, scores, save_path="output/heatmap.png"):
    """绘制词重要性热力图（旧版单行，保留给原流程用）"""
    _setup_font()
    if not words:
        return b"" if save_path is None else save_path

    fig, ax = plt.subplots(figsize=(max(4.0, len(words) * 0.8), 2))
    scores_arr = np.array(scores, dtype=np.float64).reshape(1, -1)
    im = ax.imshow(scores_arr, cmap="Reds", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(words)))
    ax.set_xticklabels(words, rotation=30, ha="right")
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.6)
    ax.set_title("Word Importance Heatmap (Attention Weights)")
    fig.tight_layout()
    return _finalize_figure(fig, save_path, "旧版词重要性热力图")
