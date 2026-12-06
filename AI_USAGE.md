# AI Usage Disclosure Report (`AI_USAGE.md`)

**Project**: Sentiment-XAI — Transparent Self-Attention Inspection & Causal Attribution  
**Repository**: `Songtaoxian/Sentiment-XAI`  
**Team Members (4)**:
- **Khongorzul Tsogbayar** (`20263832004`) — *Team Leader (Project Planning, Coordination, Documentation & QA)*
- **Tianxiao Shao** (`20253131028`) — *Lead Developer (Core Implementation: 10-Stage DistilBERT Pipeline, CLI/Streamlit/Flask Front Ends & Visualizations)*
- **Xinke Peng** (`20263132026`) — *Presenter (Speaker 1) & Project Advisor (Presentation Delivery, Design Feedback & Evaluation Suggestions)*
- **Zuohan Zhao** (`20263122010`) — *Code Optimization & Presenter (Speaker 2) (OOP Architecture Refactor, Math/Perf Fixes, Causal/Gradient XAI, 30-Sentence Benchmark, Tests & Presentation)*

---

## 1. AI Tools Used and Their Purposes

| AI Tool | Primary Purposes | Scope of Assistance |
|---|---|---|
| **Antigravity / Gemini Coding Agent** | Code audit, bug diagnosis (double-scaling & Q/K direction), OOP architecture refactoring, batched occlusion & Gradient×Input implementation, HTML5 Canvas & What-If UI optimization, 30-sentence benchmark & 12-test `unittest` authoring, and English report/slide editing | Used interactively under team supervision; every generated or modified file was reviewed, executed locally, and verified by automated tests |
| **ChatGPT / LLM Assistants** | Literature lookup (*Attention Rollout*, *Attention is not Explanation*, *ERASER Comprehensiveness/Sufficiency*) and English prose phrasing review | Conceptual lookup and clarity polish; no unverified code was copied blindly |

---

## 2. Estimated AI Contribution Breakdown

| Category | Estimated Share (%) | Explanation |
|---|---:|---|
| **Human-Authored (Design, Baseline Pipeline, Core Logic & Review)** | **40%** | Project ideation, 10-stage DistilBERT self-attention decomposition design, baseline CLI / Streamlit / Flask implementation, visualization layouts, bilingual README baseline, team review, and architectural decisions |
| **AI-Assisted (Refactored / Optimized / Debugged with AI)** | **35%** | Fixing the double-scaling ($\div\sqrt{d_k}$) and `Q[CLS]·K[focus]` bugs, consolidating 12 forward passes into 1 hooked pass, refactoring procedural modules into OOP classes, migrating DOM heatmaps to HTML5 Canvas, adding What-If interactive masking, and hardening API path validation |
| **AI-Generated (New Supporting Modules, Benchmark & Tests)** | **25%** | Strong-typed `@dataclass` schemas (`utils/schemas.py`), Facade orchestrator (`utils/pipeline.py`), `OcclusionAttributor` / `GradientInputAttributor` / `FaithfulnessEvaluator`, 30-sentence benchmark script (`evaluate_faithfulness.py`), 12-test suite (`tests/test_pipeline.py`), and initial report/slide scaffolding |

*(Note: Percentages are line- and effort-weighted estimates across the core source tree in `02_Source_Code/sentiment_xai_project/`, summing to 100%.)*

---

## 3. Module-by-Module AI Usage Details

| Module | Primary Owner(s) | AI Usage Level | Detailed Breakdown of Human vs. AI Contributions |
|---|---|---|---|
| `utils/model_loader.py` | Tianxiao Shao, Zuohan Zhao | AI-Assisted (~40% AI) | Baseline loader & OpenMP workaround authored by Tianxiao Shao; refactored with AI assistance into `SentimentModelManager` with complete snapshot checks and thread-safe lazy offline loading. |
| `utils/attention_trace.py` | Tianxiao Shao, Zuohan Zhao | AI-Assisted (~45% AI) | Core 10-stage recomputation formula and `0.00e+00` check authored by Tianxiao Shao; optimized with AI assistance into `AttentionTracer` using `@contextmanager` single-pass 6-layer hooks (11.5× speedup), unscaled/scaled separation, and `[UNK]` warnings. |
| `utils/schemas.py` | Zuohan Zhao | AI-Generated (~80% AI) | Domain schema fields designed by team; `@dataclass` contracts (`LayerMetrics`, `TraceResult`, `AnalysisResult`, `CounterfactualResult`) and legacy dict adapters drafted with AI and verified across all front ends. |
| `utils/explain.py` | Tianxiao Shao, Zuohan Zhao | AI-Assisted / Generated (~70% AI) | `merge_subwords` originally authored by Tianxiao Shao; expanded with AI assistance into `BaseAttributor` Strategy ABC, 4 polymorphic subclasses (A/B/C/D), and `FaithfulnessEvaluator` (Comprehensiveness & Sufficiency). |
| `utils/pipeline.py` | Zuohan Zhao | AI-Generated (~75% AI) | Facade requirements defined by team; `SentimentXAIPipeline` (`analyze`, `evaluate_counterfactual`, `build_web_payload`) drafted with AI and validated end-to-end. |
| `utils/visualizer.py` | Tianxiao Shao | Human-Primary (~25% AI) | All 6 matplotlib figure designs authored by Tianxiao Shao; encapsulated into `AttentionVisualizer` with `BytesIO` in-memory PNG output and 4-method titles via AI assistance. |
| `main.py` & `streamlit_app.py` | Tianxiao Shao, Zuohan Zhao | Human-Primary (~30% AI) | Initial CLI and Streamlit apps authored by Tianxiao Shao; migrated to `SentimentXAIPipeline` with A/B/C/D faithfulness displays and concurrency-safe memory figures via AI assistance. |
| `web_app.py` & `web/*` | Tianxiao Shao, Zuohan Zhao, Xinke Peng | AI-Assisted (~50% AI) | Initial Flask server & UI styling authored by Tianxiao Shao with UX feedback from Xinke Peng; optimized with AI assistance for LRU lazy figures (60.6× speedup), regex `aid` guard, offscreen `<canvas>` grid, `/api/counterfactual`, and What-If click-to-mask UI. |
| `evaluate_faithfulness.py` & `tests/test_pipeline.py` | Zuohan Zhao, Khongorzul Tsogbayar | AI-Generated (~85% AI) | Benchmark categories and QA checklist planned with Khongorzul Tsogbayar; 30-sentence benchmark and 12 `unittest` cases drafted with AI and executed locally with 12/12 passing (0 warnings). |
| `README.md`, `requirements.txt`, `run_web.bat` | Tianxiao Shao, Khongorzul Tsogbayar | AI-Assisted (~35% AI) | Original bilingual README written by Tianxiao Shao; updated with AI assistance to align with OOP architecture, benchmark results, and Python 3.14 compatibility. |

---

## 4. Verification and Team Understanding Statement

All four team members (**Khongorzul Tsogbayar**, **Tianxiao Shao**, **Xinke Peng**, and **Zuohan Zhao**) confirm that:
1. **Full Code Comprehension**: Every submitted file has been reviewed and understood by the team, including all AI-assisted refactors and AI-generated tests.
2. **Empirically Verified Results**:
   - Manual attention and residual+LayerNorm recomputation matches DistilBERT internals to **`0.00e+00`** across all **30 benchmark reviews × 6 layers (180 blocks)**.
   - All **12 automated tests** (`python -m unittest discover -s tests -v`), JS syntax checks (`node --check web/app.js`), and Python compilation checks pass cleanly with **0 warnings**.
   - 30-sentence faithfulness statistics (`Occlusion Comp 29.66% / Suff -0.20% / 80% win rate` vs. `Rollout 6.60% / 17.06%`) and CPU latency speedups (`11.5×` tracing, `60.6×` Web API) were measured directly on our local machine.
3. **Q&A Readiness**: All four members (both presenters and non-presenting developers/leader) are prepared to answer technical questions on our implementation and results.
