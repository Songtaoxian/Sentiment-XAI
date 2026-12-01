"""浏览器版：把 main.py 的 10 个阶段原样搬到本地端口上。

启动（项目目录下，用装了 torch 的 Python）：
    python web_app.py            # 默认 http://127.0.0.1:8000 ，自动开浏览器
    python web_app.py --port 9000 --no-browser

设计原则：不改动 main.py / streamlit_app.py / utils。
这里只做三件事：
    1) 复用 utils 里现成的 trace_layer / attention_rollout / merge_subwords，
       把每一步的中间张量和一个分析结果一起打包成 JSON；
    2) 复用 utils.visualizer 的四张 matplotlib 图，落盘后按需发给前端；
    3) 用 Flask 把 JSON 和图片暴露出去，前端负责渲染与交互。
"""

import argparse
import json
import os
import shutil
import sys
import threading
import time
import uuid
import webbrowser

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


def cache_dir():
    """huggingface 缓存根目录（尊重 HF_HOME / HUGGINGFACE_HUB_CACHE）。"""
    return (os.environ.get("HUGGINGFACE_HUB_CACHE")
            or os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache"),
                            "huggingface", "hub"))


def model_is_cached():
    repo = os.path.join(cache_dir(), "models--" + MODEL_NAME.replace("/", "--"))
    snaps = os.path.join(repo, "snapshots")
    return os.path.isdir(snaps) and bool(os.listdir(snaps))


def go_offline_if_cached():
    """模型已在本地缓存时切到离线模式。

    否则 from_pretrained 会对每份元数据（tokenizer_config.json / config.json …）
    先发一个 HEAD 请求探活：连不上 huggingface.co 时，单个文件要重试 5 次、
    每次连接超时 10s、退避 1+2+4+8s，累计约 65s，几个文件就是两三分钟。
    离线模式下这些请求全部跳过，模型直接从缓存读。
    """
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        return "imposed"
    if "--online" in sys.argv:
        return "online"
    if model_is_cached():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        return "cached"
    return "first-run"


OFFLINE_MODE = go_offline_if_cached()

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory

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
    plot_heads_grid,
    plot_layer_evolution,
    plot_word_importance,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "web")
OUT_DIR = os.path.join(APP_DIR, "output")
FIG_ROOT = os.path.join(OUT_DIR, "web")
MAX_TOKENS = 128

DEFAULT_TEXT = "The cake tastes great but it is too expensive"

app = Flask(__name__, static_folder=WEB_DIR, static_url_path="/static")
app.config["JSON_AS_ASCII"] = False

MODEL = None
TOKENIZER = None
_LOCK = threading.Lock()          # CPU 推理串行化，避免并发请求互相抢资源
_FIG_NAMES = {"03_heads_grid.png", "04_layer_evolution.png", "05_word_importance.png"}


# ----------------------------------------------------------------------
# 模型 / 静态资源
# ----------------------------------------------------------------------
def get_model():
    """进程内只加载一次（等价于 Streamlit 的 cache_resource）。"""
    global MODEL, TOKENIZER
    if MODEL is None:
        MODEL, TOKENIZER = load_model()
    return MODEL, TOKENIZER


def pipeline_figure():
    path = os.path.join(OUT_DIR, "01_pipeline.png")
    if not os.path.exists(path):
        plot_pipeline(path)
    return path


def prune_figures(keep=15):
    """output/web/ 下每次分析一个目录，只保留最近 keep 个，防止越攒越多。"""
    try:
        dirs = [os.path.join(FIG_ROOT, n) for n in os.listdir(FIG_ROOT)]
        dirs = [p for p in dirs if os.path.isdir(p)]
        dirs.sort(key=os.path.getmtime, reverse=True)
        for p in dirs[keep:]:
            shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass


# ----------------------------------------------------------------------
# 核心：一次分析，把所有阶段需要的数值全部算出来
# ----------------------------------------------------------------------
def _r(a, nd=3):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def analyze(text):
    model, tokenizer = get_model()
    cfg = model.config
    n_layers, n_heads, dim = cfg.n_layers, cfg.n_heads, cfg.dim
    head_dim = dim // n_heads

    aid = uuid.uuid4().hex[:12]
    fig_dir = os.path.join(FIG_ROOT, aid)
    os.makedirs(fig_dir, exist_ok=True)

    # 先做一次便宜的长度检查，避免为超长文本白跑 6 层追踪
    n_tok = len(tokenizer(text, add_special_tokens=True)["input_ids"])
    if n_tok > MAX_TOKENS:
        raise ValueError(f"文本太长（T = {n_tok} 个 subword）。请把输入控制在 {MAX_TOKENS} 个 subword 以内。")

    t0 = time.time()
    # 每层都跑一遍完整追踪（和 streamlit_app.py 的做法一致）
    traces = {l: trace_layer(model, tokenizer, text, layer=l) for l in range(n_layers)}
    tr = traces[n_layers - 1]
    tokens = tr["tokens"]
    t = len(tokens)
    attn = tr["attn_layers"]                       # [L, H, T, T]

    scores_layers = {l: traces[l]["scores"][0].cpu().numpy() for l in range(n_layers)}
    weights_layers = {l: traces[l]["weights"][0].cpu().numpy() for l in range(n_layers)}

    # ---- 关注点：最后一层 [CLS] 平均注意力最高的实词 ----
    cls_last = attn[-1].mean(axis=0)[0]
    specials = {0, t - 1}
    focus = int(max((i for i in range(t) if i not in specials), key=lambda i: cls_last[i]))
    head_idx, head_top = pick_peaked_head(weights_layers[n_layers - 1])
    head_idx = int(head_idx)

    # ---- 每层每头的两个可交互量：Q[focus]·K[CLS] 内积、C[CLS] 的 L2 范数 ----
    dot, ctx_norm = [], []
    for l in range(n_layers):
        qh, kh, ctx = traces[l]["qh"][0], traces[l]["kh"][0], traces[l]["ctx"][0]
        dot.append(_r((qh[:, focus, :] * kh[:, 0, :]).sum(-1).cpu().numpy(), 3))
        ctx_norm.append(_r(torch.linalg.norm(ctx[:, 0, :], dim=-1).cpu().numpy(), 3))

    # ---- 词级归因：最后一层多头平均 vs attention rollout ----
    last_row = attn[-1].mean(axis=0)[0]
    roll_row = attention_rollout(attn)[0]
    words, s_last = merge_subwords(tokens, last_row)
    _, s_roll = merge_subwords(tokens, roll_row)

    # ---- 四张 matplotlib 图（和命令行版同一套代码）----
    figures = {}
    try:
        p = os.path.join(fig_dir, "03_heads_grid.png")
        plot_heads_grid(attn, tokens, save_path=p)
        figures["heads"] = "03_heads_grid.png"

        p = os.path.join(fig_dir, "04_layer_evolution.png")
        plot_layer_evolution(attn, tokens, save_path=p)
        figures["layers"] = "04_layer_evolution.png"

        p = os.path.join(fig_dir, "05_word_importance.png")
        plot_word_importance(
            words,
            {f"A：最后一层 L{n_layers - 1}": s_last, "B：attention rollout": s_roll},
            save_path=p,
        )
        figures["words"] = "05_word_importance.png"
    except Exception as e:                         # 画图失败不该拖垮数值流程
        figures["error"] = str(e)

    fig_seconds = round(time.time() - t0, 2)
    prune_figures()

    # ---- 嵌入阶段的形状与范数 ----
    h0 = tr["h0"][0]
    norms = torch.linalg.norm(h0.float(), dim=-1).cpu().numpy()
    pos_rows = int(model.distilbert.embeddings.position_embeddings.weight.shape[0])

    labels = [cfg.id2label[i] for i in sorted(cfg.id2label)]
    probs = tr["probs"].tolist()

    payload = {
        "id": aid,
        "text": text,
        "tokens": tokens,
        "t": t,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "dim": dim,
        "focus": {"idx": focus, "token": tokens[focus]},
        "example_head": head_idx,
        "head_top_token": tokens[int(head_top)],
        "pred": {
            "label": tr["pred_label"],
            "confidence": round(float(tr["confidence"]), 4),
            "labels": labels,
            "probs": _r(probs, 4),
        },
        "metrics": {
            "attn_weights_max_abs_diff": float(tr["metrics"]["attn_weights_max_abs_diff"]),
            "residual_ln_max_abs_diff": float(tr["metrics"]["residual_ln_max_abs_diff"]),
            "row_sum_min": float(tr["metrics"]["row_sum_min"]),
            "row_sum_max": float(tr["metrics"]["row_sum_max"]),
        },
        "shapes": {
            "h0": [1, t, dim],
            "q": list(tr["q"].shape),
            "qh": list(tr["qh"].shape),
            "scores": list(tr["scores"].shape),
            "ctx": list(tr["ctx"].shape),
            "ctx_cat": list(tr["ctx_cat"].shape),
            "attn_out": list(tr["attn_out"].shape),
            "sa_out": list(tr["sa_out"].shape),
        },
        "embed": {
            "norms": _r(norms, 2),
            "pos_rows": pos_rows,
        },
        "dot": dot,                    # [L][H]  Q[focus]·K[CLS]
        "ctx_norm": ctx_norm,          # [L][H]  C[CLS] 的 L2 范数
        "layers": [
            {
                "l": l,
                "scores": _r(scores_layers[l], 2),
                "weights": _r(weights_layers[l], 4),
                "entropy": _r(head_entropy(weights_layers[l]), 3),
            }
            for l in range(n_layers)
        ],
        "words": words,
        "s_last": _r(s_last, 3),
        "s_roll": _r(s_roll, 3),
        "seconds": fig_seconds,
        "figures": {
            "heads": f"/api/figure/{aid}/03_heads_grid.png" if figures.get("heads") else None,
            "layers": f"/api/figure/{aid}/04_layer_evolution.png" if figures.get("layers") else None,
            "words": f"/api/figure/{aid}/05_word_importance.png" if figures.get("words") else None,
            "pipeline": "/api/pipeline.png",
        },
    }
    return payload


# ----------------------------------------------------------------------
# 路由
# ----------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip() or DEFAULT_TEXT
    try:
        with _LOCK, torch.no_grad():
            payload = analyze(text)
    except ValueError as e:         # 输入问题：400，前端直接展示原因
        return jsonify({"error": str(e)}), 400
    except Exception as e:          # 前端要能看见真实原因
        app.logger.exception("analyze failed")
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    return app.response_class(
        json.dumps(payload, ensure_ascii=False),
        mimetype="application/json",
    )


@app.route("/api/figure/<aid>/<name>")
def api_figure(aid, name):
    if name not in _FIG_NAMES:
        return jsonify({"error": "unknown figure"}), 404
    return send_from_directory(os.path.join(FIG_ROOT, aid), name)


@app.route("/api/pipeline.png")
def api_pipeline():
    path = pipeline_figure()
    return send_from_directory(os.path.dirname(path), os.path.basename(path))


@app.route("/api/health")
def api_health():
    return jsonify({"ok": True, "port": PORT})


@app.after_request
def _no_store(resp):
    """前端文件改完立刻生效，省得手动清缓存。"""
    if request.path == "/" or request.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


PORT = 8000


def main():
    global PORT
    ap = argparse.ArgumentParser(description="Sentiment XAI · 浏览器版")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--online", action="store_true",
                    help="强制联网校验/下载模型（缓存已存在时默认离线，避免每次启动干等 2~3 分钟）")
    args = ap.parse_args()
    PORT = args.port

    if OFFLINE_MODE == "cached":
        print(f"Model cached → offline mode（跳过 huggingface.co 探测，缓存：{cache_dir()}）")
    elif OFFLINE_MODE == "first-run":
        print("本地无缓存 → 首次运行需要联网下载模型")

    print("Loading model...")
    t0 = time.time()
    get_model()
    pipeline_figure()
    print(f"Model loaded. ({time.time() - t0:.1f}s)")

    url = f"http://{args.host}:{PORT}"
    print(f"\n  →  {url}\n")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    app.run(host=args.host, port=PORT, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
