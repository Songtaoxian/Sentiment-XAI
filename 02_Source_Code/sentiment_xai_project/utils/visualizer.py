import matplotlib.pyplot as plt
import numpy as np

def print_highlight_text(words, scores):
    """终端彩色打印，分数越高越红"""
    from colorama import init, Fore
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
    """绘制词重要性热力图"""
    import os
    os.makedirs("output", exist_ok=True)

    fig, ax = plt.subplots(figsize=(len(words)*0.8, 2))
    scores = np.array(scores).reshape(1, -1)
    im = ax.imshow(scores, cmap="Reds", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(words)))
    ax.set_xticklabels(words, rotation=30, ha="right")
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, shrink=0.6)
    plt.title("Word Importance Heatmap (Attention Weights)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Heatmap saved to {save_path}")
