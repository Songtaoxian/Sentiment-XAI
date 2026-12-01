"""浏览器版：把 main.py 的 10 个阶段原样搬到本地端口上。

启动（项目目录下，用装了 torch 的 Python）：
    python web_app.py            # 默认 http://127.0.0.1:8000 ，自动开浏览器
    python web_app.py --port 9000 --no-browser

设计要点：
    1) 使用 utils.attention_trace.trace_all_layers 单次前向完成 6 层追踪与逐层校验；
    2) /api/analyze 立即返回完整数值 JSON，3 张 matplotlib 图按请求懒生成并缓存落盘；
    3) 对图片路由参数执行白名单校验，防止路径穿越。
"""

import argparse
from collections import OrderedDict
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
import webbrowser

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from utils.model_loader import (
    DEFAULT_MODEL_NAME,
    enable_offline_if_cached,
    hf_cache_dir,
    load_model,
    model_is_cached,
)

MODEL_NAME = DEFAULT_MODEL_NAME
FORCE_ONLINE = "--online" in sys.argv
OFFLINE_MODE = enable_offline_if_cached(MODEL_NAME, force_online=FORCE_ONLINE)

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory

from utils.attention_trace import (
    attention_rollout,
    head_entropy,
    pick_focus_token,
    pick_peaked_head,
    trace_all_layers,
)
from utils.explain import merge_subwords
from utils.visualizer import (
    plot_heads_grid,
    plot_layer_evolution,
    plot_pipeline,
    plot_word_importance,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "web")
OUT_DIR = os.path.join(APP_DIR, "output")
FIG_ROOT = os.path.join(OUT_DIR, "web")
MAX_TOKENS = 128
MAX_CACHED_ANALYSES = 20

DEFAULT_TEXT = "The cake tastes great but it is too expensive"

app = Flask(__name__, static_folder=WEB_DIR, static_url_path="/static")
app.json.ensure_ascii = False

MODEL = None
TOKENIZER = None
_MODEL_LOCK = threading.Lock()
_LOCK = threading.Lock()          # CPU 推理串行化，避免并发请求互相抢资源
_FIG_LOCK = threading.Lock()      # matplotlib 非线程安全，绘图串行化保护
_ANALYSIS_CACHE = OrderedDict()   # aid -> 懒生图所需的轻量数据

_AID_RE = re.compile(r"^[0-9a-f]{12}$")
_FIG_NAMES = {"03_heads_grid.png", "04_layer_evolution.png", "05_word_importance.png"}


# ----------------------------------------------------------------------
# 模型 / 静态资源
# ----------------------------------------------------------------------
def cache_dir():
    """保留兼容：返回 huggingface 缓存根目录。"""
    return hf_cache_dir()


def get_model():
    """进程内只加载一次（线程安全，等价于 Streamlit 的 cache_resource）。"""
    global MODEL, TOKENIZER
    if MODEL is None:
        with _MODEL_LOCK:
            if MODEL is None:
                MODEL, TOKENIZER = load_model(MODEL_NAME, force_online=FORCE_ONLINE)
    return MODEL, TOKENIZER


def pipeline_figure():
    path = os.path.join(OUT_DIR, "01_pipeline.png")
    if not os.path.exists(path):
        with _FIG_LOCK:
            if not os.path.exists(path):
                plot_pipeline(path)
    return path


def prune_figures(keep=15):
    """output/web/ 下每次分析一个目录，只保留最近 keep 个，防止越攒越多。"""
    try:
        if not os.path.isdir(FIG_ROOT):
            return
        dirs = [os.path.join(FIG_ROOT, n) for n in os.listdir(FIG_ROOT)]
        dirs = [p for p in dirs if os.path.isdir(p)]
        dirs.sort(key=os.path.getmtime, reverse=True)
        for p in dirs[keep:]:
            shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass


def _remember_analysis(aid, ctx):
    with _FIG_LOCK:
        _ANALYSIS_CACHE[aid] = ctx
        _ANALYSIS_CACHE.move_to_end(aid)
        while len(_ANALYSIS_CACHE) > MAX_CACHED_ANALYSES:
            _ANALYSIS_CACHE.popitem(last=False)


def _ensure_figure(aid, name):
    """按需生成单张图并返回所在目录路径；若 aid 既无缓存也无落盘则返回 None。"""
    fig_dir = os.path.join(FIG_ROOT, aid)
    target = os.path.join(fig_dir, name)
    if os.path.isfile(target):
        return fig_dir

    with _FIG_LOCK:
        if os.path.isfile(target):
            return fig_dir
        ctx = _ANALYSIS_CACHE.get(aid)
        if ctx is None:
            return None

        os.makedirs(fig_dir, exist_ok=True)
        if name == "03_heads_grid.png":
            plot_heads_grid(ctx["attn"], ctx["tokens"], save_path=target)
        elif name == "04_layer_evolution.png":
            plot_layer_evolution(ctx["attn"], ctx["tokens"], save_path=target)
        elif name == "05_word_importance.png":
            plot_word_importance(
                ctx["words"],
                {
                    f"A：最后一层 L{ctx['n_layers'] - 1}": ctx["s_last"],
                    "B：attention rollout": ctx["s_roll"],
                },
                save_path=target,
            )
        prune_figures()
    return fig_dir


# ----------------------------------------------------------------------
# 核心：一次前向，把所有阶段需要的数值全部算出来（图改为按需生成）
# ----------------------------------------------------------------------
def _r(a, nd=3):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def analyze(text):
    model, tokenizer = get_model()
    cfg = model.config
    n_layers, n_heads, dim = cfg.n_layers, cfg.n_heads, cfg.dim
    head_dim = dim // n_heads

    t0 = time.time()
    # 单次前向完成 6 层追踪与逐层数值校验（替代原先 6 × 2 = 12 次前向）
    tr_all = trace_all_layers(model, tokenizer, text, max_tokens=MAX_TOKENS)
    layers_map = tr_all["layers"]
    tr = layers_map[n_layers - 1]

    tokens = tr_all["tokens"]
    t = len(tokens)
    attn = tr_all["attn_layers"]                       # [L, H, T, T]

    aid = uuid.uuid4().hex[:12]

    raw_scores_layers = {
        l: layers_map[l]["raw_scores"][0].cpu().numpy() for l in range(n_layers)
    }
    scores_layers = {
        l: layers_map[l]["scores"][0].cpu().numpy() for l in range(n_layers)
    }
    weights_layers = {
        l: layers_map[l]["weights"][0].cpu().numpy() for l in range(n_layers)
    }

    # ---- 关注点：最后一层 [CLS] 平均注意力最高的实词 ----
    cls_last = attn[-1].mean(axis=0)[0]
    focus = pick_focus_token(cls_last, t)
    head_idx, head_top = pick_peaked_head(weights_layers[n_layers - 1])
    head_idx = int(head_idx)

    # ---- 每层每头的两个可交互量：Q[CLS]·K[focus] 原始内积、C[CLS] 的 L2 范数 ----
    dot, ctx_norm = [], []
    for l in range(n_layers):
        qh = layers_map[l]["qh"][0]
        kh = layers_map[l]["kh"][0]
        ctx = layers_map[l]["ctx"][0]
        dot.append(_r((qh[:, 0, :] * kh[:, focus, :]).sum(-1).cpu().numpy(), 3))
        ctx_norm.append(_r(torch.linalg.norm(ctx[:, 0, :], dim=-1).cpu().numpy(), 3))

    # ---- 词级归因：最后一层多头平均 vs attention rollout ----
    last_row = attn[-1].mean(axis=0)[0]
    roll_row = attention_rollout(attn)[0]
    words, s_last = merge_subwords(tokens, last_row)
    _, s_roll = merge_subwords(tokens, roll_row)

    # 缓存轻量画图数据，浏览器请求 /api/figure/<aid>/<name> 时再按需绘制
    _remember_analysis(
        aid,
        {
            "tokens": tokens,
            "attn": attn,
            "words": words,
            "s_last": s_last,
            "s_roll": s_roll,
            "n_layers": n_layers,
        },
    )

    # ---- 嵌入阶段的形状与范数 ----
    h0 = tr_all["h0"][0]
    norms = torch.linalg.norm(h0.float(), dim=-1).cpu().numpy()
    pos_rows = int(model.distilbert.embeddings.position_embeddings.weight.shape[0])

    labels = [cfg.id2label[i] for i in sorted(cfg.id2label)]
    probs = tr_all["probs"].tolist()

    layers_payload = []
    for l in range(n_layers):
        lm = layers_map[l]["metrics"]
        raw_l = raw_scores_layers[l]
        sc_l = scores_layers[l]
        wt_l = weights_layers[l]
        layers_payload.append(
            {
                "l": l,
                "scores": _r(sc_l, 2),
                "weights": _r(wt_l, 4),
                "entropy": _r(head_entropy(wt_l), 3),
                "raw_min": round(float(raw_l.min()), 2),
                "raw_max": round(float(raw_l.max()), 2),
                "scaled_min": round(float(sc_l.min()), 2),
                "scaled_max": round(float(sc_l.max()), 2),
                "cls_raw_std": _r(raw_l[:, 0, :].std(axis=-1), 3),
                "cls_scaled_std": _r(sc_l[:, 0, :].std(axis=-1), 3),
                "metrics": {
                    "attn_weights_max_abs_diff": float(lm["attn_weights_max_abs_diff"]),
                    "residual_ln_max_abs_diff": float(lm["residual_ln_max_abs_diff"]),
                    "row_sum_min": float(lm["row_sum_min"]),
                    "row_sum_max": float(lm["row_sum_max"]),
                },
            }
        )

    elapsed = round(time.time() - t0, 3)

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
            "label": tr_all["pred_label"],
            "confidence": round(float(tr_all["confidence"]), 4),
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
        "dot": dot,                    # [L][H]  Q[CLS]·K[focus]（未缩放原始内积）
        "ctx_norm": ctx_norm,          # [L][H]  C[CLS] 的 L2 范数
        "layers": layers_payload,
        "words": words,
        "s_last": _r(s_last, 3),
        "s_roll": _r(s_roll, 3),
        "seconds": elapsed,
        "figures": {
            "heads": f"/api/figure/{aid}/03_heads_grid.png",
            "layers": f"/api/figure/{aid}/04_layer_evolution.png",
            "words": f"/api/figure/{aid}/05_word_importance.png",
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
    raw_text = data.get("text")
    if raw_text is None:
        text = DEFAULT_TEXT
    else:
        text = str(raw_text).strip() or DEFAULT_TEXT

    try:
        with _LOCK, torch.no_grad():
            payload = analyze(text)
    except ValueError as e:         # 输入校验问题：400，前端直接展示原因
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        app.logger.exception("analyze failed")
        return jsonify({"error": f"服务端分析失败（{type(e).__name__}）"}), 500
    return app.response_class(
        json.dumps(payload, ensure_ascii=False),
        mimetype="application/json",
    )


@app.route("/api/figure/<aid>/<name>")
def api_figure(aid, name):
    if not _AID_RE.fullmatch(aid):
        return jsonify({"error": "invalid analysis id"}), 400
    if name not in _FIG_NAMES:
        return jsonify({"error": "unknown figure"}), 404
    fig_dir = _ensure_figure(aid, name)
    if fig_dir is None:
        return jsonify({"error": "analysis figure not found or expired"}), 404
    return send_from_directory(fig_dir, name)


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
    global PORT, FORCE_ONLINE, OFFLINE_MODE
    ap = argparse.ArgumentParser(description="Sentiment XAI · 浏览器版")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--online", action="store_true",
                    help="强制联网校验/下载模型（缓存已存在时默认离线，避免每次启动干等 2~3 分钟）")
    args = ap.parse_args()
    PORT = args.port
    FORCE_ONLINE = args.online
    if FORCE_ONLINE:
        OFFLINE_MODE = "online"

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
