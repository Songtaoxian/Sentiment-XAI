# Sentiment Analysis + XAI

一个自包含的**面向对象（OOP）可解释情感分析系统**：给一句英文评论，先预测情感，再把产生预测的**整条 self-attention 10 阶段计算链路**逐层摊开（手工复算与模型内部逐位一致 `0.00e+00`），并并排对比 **4 种多态词级归因（注意力 vs 因果遮蔽 vs 梯度×输入）** 与 **交互式 What-If 反事实遮蔽**。

A self-contained, **Object-Oriented** explainable sentiment analysis system: predict the sentiment of an English review, unpack the *entire* 10-stage self-attention pipeline with **`0.00e+00` bitwise verification** across all 6 layers, compare **4 polymorphic attribution strategies (Attention vs. Causal Occlusion vs. Gradient × Input)**, and test live **What-If counterfactual word masking**.

模型 / Model：`distilbert-base-uncased-finetuned-sst-2-english`（6 层 × 12 头，hidden 768，`d_k = 64`），支持自动离线缓存加速（0.2 s 冷启动）与非英文高 `[UNK]` 比例预警。

**目录 / Contents** — [English](#english) · [中文](#中文)

---

<a id="english"></a>
## English

### Three front ends, one OOP pipeline

| Front end | Entry point | Highlights |
|---|---|---|
| CLI | `python main.py` | 10-stage terminal trace, A/B/C/D attribution + faithfulness, 6 PNGs in `output/` |
| Streamlit | `streamlit run streamlit_app.py` | 4 interactive tabs, A/B/C/D switcher, concurrency-safe in-memory PNGs |
| Flask + Canvas Web | `python web_app.py` → `http://127.0.0.1:8000` | Single-page explorer, HTML5 `<canvas>` heatmaps, click-to-mask What-If panel |
| 30-Sentence Benchmark | `python evaluate_faithfulness.py` | Batch Comprehensiveness ↑ & Sufficiency ↓ benchmark across 5 review categories |

All interfaces call the same **`SentimentXAIPipeline`** Facade (`utils/pipeline.py`), guaranteeing identical numerical outputs everywhere.

### OOP Architecture & Key Modules

```
02_Source_Code/sentiment_xai_project/
├── main.py                      # SentimentCLIRunner (CLI front end)
├── web_app.py                   # SentimentXAIWebService + FigureCacheStore (Flask API)
├── streamlit_app.py             # 4-tab Streamlit dashboard
├── evaluate_faithfulness.py     # FaithfulnessBenchmark (30-sentence evaluation suite)
├── run_web.bat                  # Windows launcher (prefers .venv, sets PYTHONUTF8=1)
├── requirements.txt
├── web/                         # HTML5 Canvas static front end (index.html, style.css, app.js)
├── tests/
│   └── test_pipeline.py         # 12 unittest checks (OOP, math parity, occlusion, counterfactual, security)
└── utils/
    ├── schemas.py               # @dataclass contracts (LayerMetrics, TraceResult, AnalysisResult, CounterfactualResult)
    ├── model_loader.py          # SentimentModelManager (complete snapshot check, auto offline mode, thread-safe load)
    ├── attention_trace.py       # AttentionTracer (single-pass 6-layer @contextmanager hooks, 0.00e+00 check, [UNK] warn)
    ├── explain.py               # BaseAttributor (ABC) + 4 subclasses (A/B/C/D) + FaithfulnessEvaluator
    ├── visualizer.py            # AttentionVisualizer (6 figures, disk or BytesIO bytes)
    └── pipeline.py              # SentimentXAIPipeline Facade (analyze, evaluate_counterfactual, build_web_payload)
```

### The ten stages & four attribution strategies

1. **Stages 0–7 (Single-Layer Mechanistic Verification)**: Tokenization → Word+Pos Embeddings → Q/K/V (`Q[CLS]·K[focus]`) → Unscaled Scores `S_raw = Q·Kᵀ` → Scaled Scores `S = S_raw / √64` → Softmax `A` → Weighted Sum `C = A·V` → `sa_layer_norm(W_O·C + X_l)`. Recomputed weights and post-LayerNorm outputs match DistilBERT internals to **`0.00e+00`** across all 6 layers in **1 single forward pass** (`153.5 ms → 13.3 ms`, **11.5× speedup**).
2. **Stage 8 (Cross-Layer Evolution)**: Inspect `[CLS]` focus and normalized head entropy across all `6 × 12 = 72` heads.
3. **Stage 9 (4-Way Attribution & Faithfulness)**:
   - **A — `LastLayerAttributor`**: Layer 5 `[CLS]` 12-head mean attention.
   - **B — `AttentionRolloutAttributor`**: Cross-layer `Ã_l = 0.5·A_l + 0.5·I` rollout (Abnar & Zuidema, 2020).
   - **C — `OcclusionAttributor`**: Batched Leave-One-Out word masking ($\Delta P = P(y\mid x) - P(y\mid x_{\setminus w})$).
   - **D — `GradientInputAttributor`**: Signed first-order input sensitivity ($\nabla_e \text{logit}_y \cdot e$).

#### 30-Sentence Faithfulness Benchmark (`python evaluate_faithfulness.py`)

Verified across **30 diverse English reviews (180 Transformer blocks, max error `0.00e+00`)**:

| Strategy | Comprehensiveness ↑ (Mean ± Std) | Sufficiency ↓ (Mean ± Std) | Top-1 Win Rate |
|---|---:|---:|---:|
| A: Last-Layer Mean | `14.13% ± 33.78%` | `6.60% ± 19.68%` | `9/30 (30.0%)` |
| B: Attention Rollout | `6.60% ± 25.45%` | `17.06% ± 29.84%` | `5/30 (16.7%)` |
| **C: Causal Occlusion (ΔP)** | **`29.66% ± 40.35%`** | **`-0.20% ± 5.13%`** | **`24/30 (80.0%)`** |
| D: Gradient × Input | `6.72% ± 24.87%` | `36.50% ± 36.31%` | `3/30 (10.0%)` |

### Quick start

```bash
git clone https://github.com/Songtaoxian/Sentiment-XAI.git
cd Sentiment-XAI/02_Source_Code/sentiment_xai_project

python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
# If huggingface.co is unreachable on first run (PowerShell): $env:HF_ENDPOINT = "https://hf-mirror.com"

python web_app.py               # Flask + Canvas Web UI (http://127.0.0.1:8000) or double-click run_web.bat
python main.py                  # Interactive CLI
streamlit run streamlit_app.py  # Streamlit dashboard
python evaluate_faithfulness.py # 30-sentence faithfulness benchmark
python -m unittest discover -s tests -v  # 12 automated regression tests
```

#### Web JSON API

| Endpoint | Method | Description |
|---|---|---|
| `/api/analyze` | `POST {"text": "..."}` | Full 6-layer trace, A/B/C/D attributions, Comprehensiveness/Sufficiency, `[UNK]` warnings & lazy figure URLs |
| `/api/counterfactual` | `POST {"text": "...", "masked_indices": [4, 7]}` | Live What-If word masking (~15 ms CPU): original vs. masked probabilities & flip flag |
| `/api/figure/<aid>/<name>` | `GET` | On-demand PNG (`03_heads_grid.png`, `04_layer_evolution.png`, `05_word_importance.png`; strict regex `aid` guard) |
| `/api/pipeline.png` | `GET` | Overview diagram (`output/01_pipeline.png`) |
| `/api/health` | `GET` | `{"ok": true, "port": 8000}` |

---

<a id="中文"></a>
## 中文

### 三个前端，同一套 OOP 内核

| 前端 / 工具 | 启动命令 | 核心能力 |
|---|---|---|
| 命令行 | `python main.py` | 打印 10 个阶段与 A/B/C/D 归因及忠实度，导出 6 张图到 `output/` |
| Streamlit | `streamlit run streamlit_app.py` | 4 个交互页签，A/B/C/D 高亮切换，内存 PNG 流避免并发写冲突 |
| Flask + Canvas 网页 | `python web_app.py` → `http://127.0.0.1:8000` | 单页交互、HTML5 `<canvas>` 热力图、**点击任意词实时 `[MASK]` 反事实翻转** |
| 30 句基准评测 | `python evaluate_faithfulness.py` | 5 类 30 条英文评论批量评估 Comprehensiveness ↑ 与 Sufficiency ↓ |

### OOP 架构设计要点

- **外观模式 (`SentimentXAIPipeline`)**：位于 `utils/pipeline.py`，三端统一调用 `analyze(text)` 与 `evaluate_counterfactual(text, masked_indices)`，彻底消除重复拼装。
- **策略模式 + 抽象基类 (`BaseAttributor(ABC)`)**：位于 `utils/explain.py`，统一封装 A（最后一层）、B（Attention Rollout）、C（批量因果遮蔽 Occlusion）、D（Gradient × Input）4 个多态子类及 `FaithfulnessEvaluator` 忠实度评估器。
- **单次前向追踪 (`AttentionTracer`)**：位于 `utils/attention_trace.py`，通过 `@contextmanager` 在 **1 次前向**内挂载/卸载全部 6 层 Hook（12→1 前向提速 **11.5×**），严格区分未缩放 $Q K^\top$ 与缩放 $Q K^\top / \sqrt{64}$，全层校验误差 **`0.00e+00`**，并自动检测高 `[UNK]` 占比（$\ge 20\%$ 触发非英文预警）。
- **强类型契约与封装**：`utils/schemas.py` 提供 `@dataclass` 领域对象；`SentimentModelManager` 校验本地快照完整后自动切离线模式（冷启动 `0.2 s`）；`FigureCacheStore` 管理 LRU 懒生图与正则路径防穿越（`/api/analyze` 从 `1.88 s` 降至 `31 ms`，提速 **60.6×**）。

### 快速开始与验证

```bash
cd Sentiment-XAI/02_Source_Code/sentiment_xai_project
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
# 首次下载如遇 huggingface.co 连接受限（PowerShell）：$env:HF_ENDPOINT = "https://hf-mirror.com"

python web_app.py                        # 浏览器版（或直接双击 run_web.bat）
python main.py                           # 命令行版
streamlit run streamlit_app.py           # Streamlit 版
python evaluate_faithfulness.py          # 运行 30 句忠实度基准评测
python -m unittest discover -s tests -v  # 运行 12 项自动化单元测试
```

### 参考资料

- Sanh et al., *DistilBERT, a distilled version of BERT* (2019)
- Abnar & Zuidema, *Quantifying Attention Flow in Transformers* (2020) — Attention Rollout
- Jain & Wallace, *Attention is not Explanation* (2019); DeYoung et al., *ERASER: Comprehensiveness & Sufficiency* (2020)
