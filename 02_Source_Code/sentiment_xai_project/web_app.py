"""浏览器版：基于 SentimentXAIPipeline 与 FigureCacheStore 的 Flask Web 服务。

启动（项目目录下，用装了 torch 的 Python）：
    python web_app.py            # 默认 http://127.0.0.1:8000 ，自动开浏览器
    python web_app.py --port 9000 --no-browser

OOP 架构：
    - SentimentXAIPipeline : 统一模型管理、1 次前向 6 层追踪、A/B/C 多态归因与忠实度评估
    - FigureCacheStore     : 线程安全的 LRU 懒生图缓存与磁盘目录清理，防止并发写冲突与路径穿越
    - SentimentXAIWebService: 封装推理串行锁、路由注册与 JSON 响应，彻底消除模块级全局变量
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
from typing import Dict, Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from flask import Flask, jsonify, request, send_from_directory
import torch

from utils.model_loader import DEFAULT_MODEL_NAME, SentimentModelManager
from utils.pipeline import SentimentXAIPipeline
from utils.schemas import AnalysisResult
from utils.visualizer import AttentionVisualizer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "web")
OUT_DIR = os.path.join(APP_DIR, "output")
FIG_ROOT = os.path.join(OUT_DIR, "web")
MAX_TOKENS = 128
DEFAULT_TEXT = "The cake tastes great but it is too expensive"
MODEL_NAME = DEFAULT_MODEL_NAME


class FigureCacheStore:
    """管理 Web 端 matplotlib 图像的懒生成、有界 LRU 缓存与目录清理。"""

    AID_PATTERN = re.compile(r"^[0-9a-f]{12}$")
    ALLOWED_FIGURES = frozenset(
        {"03_heads_grid.png", "04_layer_evolution.png", "05_word_importance.png"}
    )

    def __init__(
        self,
        out_dir: str = OUT_DIR,
        fig_root: str = FIG_ROOT,
        visualizer: Optional[AttentionVisualizer] = None,
        max_cached_analyses: int = 20,
        keep_dirs: int = 15,
    ) -> None:
        self.out_dir = out_dir
        self.fig_root = fig_root
        self.visualizer = visualizer or AttentionVisualizer()
        self.max_cached_analyses = max_cached_analyses
        self.keep_dirs = keep_dirs
        self._lock = threading.Lock()
        self._cache: "OrderedDict[str, Dict[str, object]]" = OrderedDict()

    @classmethod
    def is_valid_aid(cls, aid: str) -> bool:
        return bool(cls.AID_PATTERN.fullmatch(aid))

    @classmethod
    def is_allowed_figure(cls, name: str) -> bool:
        return name in cls.ALLOWED_FIGURES

    def ensure_pipeline_figure(self) -> str:
        """确保机制总览流程图已生成并返回路径（线程安全）。"""
        path = os.path.join(self.out_dir, "01_pipeline.png")
        if not os.path.exists(path):
            with self._lock:
                if not os.path.exists(path):
                    self.visualizer.plot_pipeline(path)
        return path

    def remember(self, aid: str, result: AnalysisResult) -> None:
        """缓存轻量画图上下文，供浏览器请求图片时按需绘制。"""
        ctx = {
            "tokens": result.trace.tokens,
            "attn": result.trace.attn_layers,
            "words": result.words,
            "score_dict": SentimentXAIPipeline.word_importance_score_dict(result),
        }
        with self._lock:
            self._cache[aid] = ctx
            self._cache.move_to_end(aid)
            while len(self._cache) > self.max_cached_analyses:
                self._cache.popitem(last=False)

    def ensure_figure(self, aid: str, name: str) -> Optional[str]:
        """按需生成指定分析 ID 的单张 PNG 并返回目录路径。"""
        fig_dir = os.path.join(self.fig_root, aid)
        target = os.path.join(fig_dir, name)
        if os.path.isfile(target):
            return fig_dir

        with self._lock:
            if os.path.isfile(target):
                return fig_dir
            ctx = self._cache.get(aid)
            if ctx is None:
                return None

            os.makedirs(fig_dir, exist_ok=True)
            if name == "03_heads_grid.png":
                self.visualizer.plot_heads_grid(ctx["attn"], ctx["tokens"], save_path=target)
            elif name == "04_layer_evolution.png":
                self.visualizer.plot_layer_evolution(ctx["attn"], ctx["tokens"], save_path=target)
            elif name == "05_word_importance.png":
                self.visualizer.plot_word_importance(
                    ctx["words"], ctx["score_dict"], save_path=target
                )
            self.prune()
        return fig_dir

    def prune(self) -> None:
        """只保留最近 keep_dirs 个分析图像目录，避免磁盘无限增长。"""
        try:
            if not os.path.isdir(self.fig_root):
                return
            dirs = [os.path.join(self.fig_root, n) for n in os.listdir(self.fig_root)]
            dirs = [p for p in dirs if os.path.isdir(p)]
            dirs.sort(key=os.path.getmtime, reverse=True)
            for p in dirs[self.keep_dirs :]:
                shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass


class SentimentXAIWebService:
    """封装 Flask 应用、推理串行锁、分析服务与 HTTP 路由。"""

    def __init__(
        self,
        pipeline: Optional[SentimentXAIPipeline] = None,
        figure_store: Optional[FigureCacheStore] = None,
        web_dir: str = WEB_DIR,
        port: int = 8000,
    ) -> None:
        self.pipeline = pipeline or SentimentXAIPipeline(
            model_manager=SentimentModelManager(
                DEFAULT_MODEL_NAME, force_online=("--online" in sys.argv)
            ),
            max_tokens=MAX_TOKENS,
        )
        self.figure_store = figure_store or FigureCacheStore(
            visualizer=self.pipeline.visualizer
        )
        self.web_dir = web_dir
        self.port = port
        self._infer_lock = threading.Lock()

        self.app = Flask(__name__, static_folder=self.web_dir, static_url_path="/static")
        self.app.json.ensure_ascii = False
        self._register_routes()

    def analyze(self, text: str) -> Dict[str, object]:
        """线程安全地执行全流程分析、登记懒生图上下文并返回前端 JSON 载荷。"""
        with self._infer_lock:
            result = self.pipeline.analyze(text, max_tokens=MAX_TOKENS)
        aid = uuid.uuid4().hex[:12]
        self.figure_store.remember(aid, result)
        return self.pipeline.build_web_payload(result, aid)

    def counterfactual(self, text: str, masked_indices) -> Dict[str, object]:
        """线程安全地执行 What-If 反事实遮蔽对比。"""
        if not isinstance(masked_indices, list):
            raise ValueError("masked_indices 必须为 JSON 数组。")
        with self._infer_lock:
            cf = self.pipeline.evaluate_counterfactual(
                text, masked_indices, max_tokens=MAX_TOKENS
            )
        return cf.to_dict()

    def _register_routes(self) -> None:
        app = self.app

        @app.route("/")
        def index():
            return send_from_directory(self.web_dir, "index.html")

        @app.route("/api/analyze", methods=["POST"])
        def api_analyze():
            data = request.get_json(silent=True) or {}
            raw_text = data.get("text")
            text = DEFAULT_TEXT if raw_text is None else (str(raw_text).strip() or DEFAULT_TEXT)
            try:
                payload = self.analyze(text)
            except ValueError as e:
                return jsonify({"error": str(e)}), 400
            except Exception as e:
                app.logger.exception("analyze failed")
                return jsonify({"error": f"服务端分析失败（{type(e).__name__}）"}), 500
            return app.response_class(
                json.dumps(payload, ensure_ascii=False),
                mimetype="application/json",
            )

        @app.route("/api/counterfactual", methods=["POST"])
        def api_counterfactual():
            data = request.get_json(silent=True) or {}
            raw_text = data.get("text")
            text = DEFAULT_TEXT if raw_text is None else (str(raw_text).strip() or DEFAULT_TEXT)
            masked_indices = data.get("masked_indices", [])
            try:
                payload = self.counterfactual(text, masked_indices)
            except ValueError as e:
                return jsonify({"error": str(e)}), 400
            except Exception as e:
                app.logger.exception("counterfactual failed")
                return jsonify({"error": f"反事实评估失败（{type(e).__name__}）"}), 500
            return app.response_class(
                json.dumps(payload, ensure_ascii=False),
                mimetype="application/json",
            )

        @app.route("/api/figure/<aid>/<name>")
        def api_figure(aid: str, name: str):
            if not self.figure_store.is_valid_aid(aid):
                return jsonify({"error": "invalid analysis id"}), 400
            if not self.figure_store.is_allowed_figure(name):
                return jsonify({"error": "unknown figure"}), 404
            fig_dir = self.figure_store.ensure_figure(aid, name)
            if fig_dir is None:
                return jsonify({"error": "analysis figure not found or expired"}), 404
            return send_from_directory(fig_dir, name)

        @app.route("/api/pipeline.png")
        def api_pipeline():
            path = self.figure_store.ensure_pipeline_figure()
            return send_from_directory(os.path.dirname(path), os.path.basename(path))

        @app.route("/api/health")
        def api_health():
            return jsonify({"ok": True, "port": self.port})

        @app.after_request
        def _no_store(resp):
            """前端文件改完立刻生效，省得手动清缓存。"""
            if request.path == "/" or request.path.startswith("/static/"):
                resp.headers["Cache-Control"] = "no-store"
            return resp

    def run(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        open_browser: bool = True,
        force_online: bool = False,
    ) -> None:
        self.port = port
        mgr = self.pipeline.model_manager
        if force_online:
            mgr.force_online = True
            mgr.offline_mode = "online"

        if mgr.offline_mode == "cached":
            print(f"Model cached → offline mode（跳过 huggingface.co 探测，缓存：{mgr.cache_dir}）")
        elif mgr.offline_mode == "first-run":
            print("本地无缓存 → 首次运行需要联网下载模型")

        print("Loading model...")
        t0 = time.time()
        self.pipeline.ensure_ready()
        self.figure_store.ensure_pipeline_figure()
        print(f"Model loaded. ({time.time() - t0:.1f}s)")

        url = f"http://{host}:{port}"
        print(f"\n  →  {url}\n")
        if open_browser:
            threading.Timer(1.2, lambda: webbrowser.open(url)).start()

        self.app.run(host=host, port=port, threaded=True, use_reloader=False)


# 默认服务实例与 WSGI / 兼容导出
service = SentimentXAIWebService()
app = service.app


def cache_dir() -> str:
    return service.pipeline.model_manager.cache_dir


def get_model():
    return service.pipeline.model_manager.load()


def analyze(text: str) -> Dict[str, object]:
    return service.analyze(text)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sentiment XAI · 浏览器版")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument(
        "--online",
        action="store_true",
        help="强制联网校验/下载模型（缓存已存在时默认离线，避免每次启动干等 2~3 分钟）",
    )
    args = ap.parse_args()
    service.run(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        force_online=args.online,
    )


if __name__ == "__main__":
    main()
