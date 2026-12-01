# Team 8 · Sentiment Analysis + XAI

一个自包含的可解释情感分析 demo：给一句英文评论，先预测情感，再把产生这个解释的**整条 self-attention
计算链路**摊开——每个张量形状都打印出来，每一步手工复算的结果都和模型内部数值逐项对齐。

A self-contained demo of explainable sentiment classification: predict the sentiment of an English
review, then walk through the *entire* self-attention computation that produced the explanation —
every tensor shape printed, every hand-rebuilt intermediate checked against the model's internals.

模型 / Model：`distilbert-base-uncased-finetuned-sst-2-english`（6 层 × 12 头，hidden 768，
`d_k = 64`），加载时开启 `output_attentions=True`。仅支持英文输入，中文会得到无意义的结果。

**目录 / Contents** — [English](#english) · [中文](#中文)

---

<a id="english"></a>
## English

### Three front ends, one pipeline

| | entry point | what you get |
|---|---|---|
| CLI | `python main.py` | the 10 stages printed to the terminal, 5 figures in `output/` |
| Streamlit | `streamlit run streamlit_app.py` | 4 tabs, layer / head selectors |
| Flask web | `python web_app.py` → `http://127.0.0.1:8000` | one page, everything below, interactive heatmaps |

All three call the same `utils/` code, so the numbers are identical — the front ends only change
how the result is presented.

### The ten stages

| # | stage | tensor |
|---|---|---|
| 0 | tokenisation | subwords `T`, `##` marks the continuation of a word |
| 1 | word + position embedding | `X_l` `[1, T, 768]` |
| 2 | linear projection + split heads | `Q / K / V` `[1, T, 768]` → `[1, H, T, 64]` |
| 3 | score | `S = Q·Kᵀ` `[1, H, T, T]` |
| 4 | scale | `S / √d_k`, `√64 = 8` |
| 5 | softmax over `-1` | `A` `[1, H, T, T]`, every row sums to 1 |
| 6 | weighted sum | `C = A·V` `[1, H, T, 64]` → concat `[1, T, 768]` |
| 7 | output projection + residual + LayerNorm | `sa_layer_norm(W_O·C + X_l)` |
| 8 | repeat over 6 blocks | attention is recomputed per layer, never shared |
| 9 | word-level attribution | last layer (head-averaged) vs. attention rollout |

Stage 7 is the honesty check: the hand-rebuilt lift (`W_O·C + X_l` → LayerNorm) and the softmax
weights are compared against `outputs.attentions` and the block's `sa_layer_norm` output. The
maximum absolute difference is reported; `0.00e+00` means bit-identical, i.e. the same floating
point operations in the same order.

For stage 9, sub-tokens are merged back into words (`##xx` → append) and scores normalised to
`[0, 1]`. Two attributions are shown side by side:

- **A — last layer**: `[CLS]`'s attention in layer 5, averaged over the 12 heads.
- **B — attention rollout**: `Ã_l = 0.5·A_l + 0.5·I` (residual path), multiplied across layers with
  row re-normalisation, following Abnar & Zuidema (2020).

Rollout spreads weight onto function words such as *the*: it is smoother, but smoother is not the
same as more faithful — which is exactly the standard criticism of attention-as-explanation.

### Quick start

```bash
git clone https://github.com/Songtaoxian/Sentiment-XAI.git
cd Sentiment-XAI/02_Source_Code/sentiment_xai_project

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

python -m pip install -r requirements.txt
```

Then pick a front end:

```bash
python main.py                   # CLI
streamlit run streamlit_app.py   # Streamlit
python web_app.py                # Flask, http://127.0.0.1:8000
```

`main.py` and `web_app.py` must be launched **from the project root**
(`02_Source_Code/sentiment_xai_project`), otherwise `from utils.* import ...` fails with
`ModuleNotFoundError`.

On Windows you can also just double-click `run_web.bat`, which finds a working interpreter and
opens the browser for you. Tested with Python 3.13 and torch 2.15 (CPU).

### Web app

```bash
python web_app.py                       # 127.0.0.1:8000, opens the browser after ~1s
python web_app.py --port 9000           # different port
python web_app.py --no-browser          # don't open a browser
python web_app.py --online              # force the Hugging Face metadata check
```

The page contains, in order: the prediction with both class probabilities and the two verification
errors, the mechanism overview figure, an **interactive single-head view** (pick layer 0–5 and head
0–11; raw scores and post-softmax weights side by side, hover any cell for its `query → key`
value), the ten stages rendered as cards that follow the layer/head selection, and finally the
6×12 head grid, the layer evolution and the word-importance heatmap.

Design constraints, for the record:

- `main.py`, `streamlit_app.py` and `utils/` are **untouched** — the server only imports them.
- The model is loaded once per process; one analysis (6 layer traces + 3 figures) takes ~2 s on CPU.
- Figures for each run go to `output/web/<id>/`; only the 15 most recent directories are kept.
- Input is capped at 128 subwords — the whole `L × H × T × T` stack is shipped to the browser, and
  longer sequences make the page slow rather than more informative. Over-long input returns HTTP
  400 with the reason.

#### JSON API

| endpoint | method | returns |
|---|---|---|
| `/api/analyze` | POST `{"text": "..."}` | all stage data: tokens, per-layer scores/weights/entropy, shapes, metrics, word attributions, figure URLs |
| `/api/figure/<id>/<name>` | GET | one generated PNG (`03_heads_grid.png`, `04_layer_evolution.png`, `05_word_importance.png`) |
| `/api/pipeline.png` | GET | the overview figure (`output/01_pipeline.png`) |
| `/api/health` | GET | `{"ok": true, "port": 8000}` |

### Project structure

```
02_Source_Code/sentiment_xai_project/
├── main.py                 # CLI: interactive loop, prints the 10 stages
├── streamlit_app.py        # Streamlit front end
├── web_app.py              # Flask backend for the browser front end
├── run_web.bat             # one-click launcher (Windows)
├── requirements.txt
├── web/                    # static front end served by web_app.py
│   ├── index.html
│   ├── style.css
│   └── app.js
└── utils/
    ├── model_loader.py     # loads model + tokenizer
    ├── attention_trace.py  # per-layer trace, rollout, head entropy
    ├── explain.py          # forward pass, attention extraction, subword merge
    └── visualizer.py       # the five matplotlib figures + coloured terminal output
```

`utils/attention_trace.py` is the core: `trace_layer()` replays one block step by step (forward
hooks grab the real `q_lin / k_lin / v_lin / sa_layer_norm` outputs), `attention_rollout()` does the
cross-layer accumulation, and `head_entropy()` measures how concentrated each head is (0 = one
token, 1 = uniform).

### Figures

Written to `output/` by the CLI, and to `output/web/<id>/` by the web app:

| file | content |
|---|---|
| `01_pipeline.png` | the whole forward pass, with the hand-rebuilt steps boxed in red |
| `02_mechanism.png` | one head: raw scores vs. post-softmax weights |
| `03_heads_grid.png` | 6 × 12 attention matrices, each normalised by its own maximum |
| `04_layer_evolution.png` | `[CLS]`'s attention (head-averaged) across layers |
| `05_word_importance.png` | word-level attribution: last layer vs. rollout |
| `heatmap.png` | legacy single-row word-importance heatmap |

`output/` is git-ignored — the figures are regenerated on every run.

### Notes and known issues

- **Hugging Face is contacted on every `from_pretrained` call**, even with the weights already
  cached. On a restricted network each metadata file (tokenizer config, model config, …) retries 5
  times with a 10 s connect timeout and 1→2→4→8 s backoff, i.e. ~65 s per file — a cold start ends
  up waiting two to three minutes before it silently falls back to the cache. `web_app.py` detects
  a completed cache and switches to offline mode automatically (`--online` overrides this); for the
  other two entry points set it yourself:
  ```powershell
  $env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
  ```
- **Duplicate OpenMP runtime.** An Anaconda base environment ships its own Intel MKL, so importing
  PyTorch alongside it aborts with `OMP: Error #15: Initializing libiomp5md.dll, but found
  libiomp5md.dll already initialized`. `utils/model_loader.py` sets `KMP_DUPLICATE_LIB_OK=TRUE`
  before importing torch to get past it. That is an escape hatch, not a fix — it can in principle
  hide real OpenMP problems. A clean virtualenv is the better answer.
- **Attention ≠ explanation.** The whole point of showing stages 3–7 numerically is to keep the
  claim honest: what is verified is that the reported weights are *the* weights the model computed,
  not that they *justify* the prediction. Stage 9 deliberately puts a second, differently-biased
  attribution next to the first one.

### References

- Sanh et al., *DistilBERT, a distilled version of BERT* (2019)
- Abnar & Zuidema, *Quantifying Attention Flow in Transformers* (2020) — attention rollout
- Jain & Wallace, *Attention is not Explanation* (2019); Wiegreffe & Pinter, *Attention is not not
  Explanation* (2019)

---

<a id="中文"></a>
## 中文

### 三个前端，同一套流程

| | 入口 | 得到什么 |
|---|---|---|
| 命令行 | `python main.py` | 终端里打印十个阶段，`output/` 里出 5 张图 |
| Streamlit | `streamlit run streamlit_app.py` | 4 个页签，可切换层 / 头 |
| Flask 网页 | `python web_app.py` → `http://127.0.0.1:8000` | 单页展示全部内容，热力图表可交互 |

三者调用的都是同一份 `utils/` 代码，所以**数值完全一致**，前端只负责换一种呈现方式。

### 十个阶段

对一次前向，流程依次拆出：

| # | 阶段 | 张量 |
|---|---|---|
| 0 | 分词 | subword 序列，长度 `T`；`##` 前缀表示同一个词的后半段 |
| 1 | 词嵌入 + 位置嵌入 | `X_l` `[1, T, 768]` |
| 2 | 线性投影 + 拆多头 | `Q / K / V` `[1, T, 768]` → `[1, H, T, 64]` |
| 3 | 打分 | `S = Q·Kᵀ` `[1, H, T, T]` |
| 4 | 缩放 | `S / √d_k`，`√64 = 8` |
| 5 | 按最后一维 softmax | `A` `[1, H, T, T]`，每行求和 = 1 |
| 6 | 加权求和 | `C = A·V` `[1, H, T, 64]` → 拼头 `[1, T, 768]` |
| 7 | 输出投影 + 残差 + LayerNorm | `sa_layer_norm(W_O·C + X_l)` |
| 8 | 在 6 个 block 里重复 | 注意力逐层重算，层与层之间不共享 |
| 9 | 词级归因 | 最后一层（多头平均）vs attention rollout |

第 7 步是可信度的关键：把手工复算出的 softmax 权重、以及 `W_O·C + X_l` 再过 LayerNorm 的结果，
分别与 `outputs.attentions` 和该 block 内部 `sa_layer_norm` 的输出逐元素比对，报告最大绝对误差。
`0.00e+00` 表示逐位相同——同样的浮点运算、同样的顺序，说明这条链路不是"看起来像"，而是真的复现了。

第 9 步先把 subword 合并回原词（`##xx` 拼接到上一个词），再把分数按最大值归一化到 `[0, 1]`。
两种归因并排给出：

- **方案 A — 最后一层**：第 5 层 `[CLS]` 那一行，对 12 个头取平均。
- **方案 B — attention rollout**：`Ã_l = 0.5·A_l + 0.5·I`（补上残差通路），跨层连乘并逐步按行归一化，
  依据 Abnar & Zuidema (2020)。

rollout 会把权重摊到 *the* 这类虚词上：它更平滑，但平滑不等于更可信——这正是"注意力即解释"被批评的地方。

### 快速开始

```bash
git clone https://github.com/Songtaoxian/Sentiment-XAI.git
cd Sentiment-XAI/02_Source_Code/sentiment_xai_project

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

python -m pip install -r requirements.txt
```

然后挑一个前端：

```bash
python main.py                   # 命令行
streamlit run streamlit_app.py   # Streamlit
python web_app.py                # Flask 网页，http://127.0.0.1:8000
```

`main.py` 和 `web_app.py` 必须**在项目根目录**（`02_Source_Code/sentiment_xai_project`）下启动，
否则 `from utils.* import ...` 会报 `ModuleNotFoundError`。

Windows 上也可以直接双击 `run_web.bat`，它会自己找可用的解释器并打开浏览器。
已在 Python 3.13 + torch 2.15（CPU）上验证。

### 网页版

```bash
python web_app.py                       # 默认 127.0.0.1:8000，约 1 秒后自动开浏览器
python web_app.py --port 9000           # 换端口
python web_app.py --no-browser          # 不自动开浏览器
python web_app.py --online              # 强制走一次 Hugging Face 元数据校验
```

页面从上到下依次是：预测结果（含两类概率条、两项校验误差）、机制流程图、**单头交互视图**
（选 0–5 层、0–11 头，左原始打分右 softmax 权重，悬停任意格看 `query → key` 的数值）、
随层/头联动更新的十个阶段卡片，最后是 6×12 头矩阵全景、层间演化、词级归因热力图。

几条设计约束，供后续维护参考：

- `main.py`、`streamlit_app.py`、`utils/` **一行未改**，服务端只是 import 它们。
- 模型在进程内只加载一次；一次分析（6 层追踪 + 3 张图）在 CPU 上约 2 秒。
- 每次分析的图落在 `output/web/<id>/`，只保留最近 15 个目录，自动清理。
- 输入上限 128 个 subword：整份 `L × H × T × T` 要送到浏览器，序列再长只会让页面变卡，不会更有信息量。
  超长输入返回 HTTP 400 并带上原因。

#### JSON 接口

| 接口 | 方法 | 返回 |
|---|---|---|
| `/api/analyze` | POST `{"text": "..."}` | 全部阶段数据：token、每层打分/权重/熵、形状、校验误差、词级归因、图片地址 |
| `/api/figure/<id>/<name>` | GET | 单张图（`03_heads_grid.png`、`04_layer_evolution.png`、`05_word_importance.png`） |
| `/api/pipeline.png` | GET | 机制流程图（`output/01_pipeline.png`） |
| `/api/health` | GET | `{"ok": true, "port": 8000}` |

### 项目结构

```
02_Source_Code/sentiment_xai_project/
├── main.py                 # 命令行：交互循环，打印十个阶段
├── streamlit_app.py        # Streamlit 前端
├── web_app.py              # 网页版的 Flask 后端
├── run_web.bat             # Windows 一键启动
├── requirements.txt
├── web/                    # web_app.py 托管的静态前端
│   ├── index.html
│   ├── style.css
│   └── app.js
└── utils/
    ├── model_loader.py     # 加载模型 + tokenizer
    ├── attention_trace.py  # 单层追踪、rollout、头熵
    ├── explain.py          # 前向、取注意力、subword 合并
    └── visualizer.py       # 5 张 matplotlib 图 + 终端彩色输出
```

核心在 `utils/attention_trace.py`：`trace_layer()` 用一个 block 的 forward hook 抓取真实的
`q_lin / k_lin / v_lin / sa_layer_norm` 输出，再逐步重算；`attention_rollout()` 做跨层累积；
`head_entropy()` 量化每个头的集中程度（0 = 只看一个词，1 = 均匀分散）。

### 输出图片

命令行版写到 `output/`，网页版写到 `output/web/<id>/`：

| 文件 | 内容 |
|---|---|
| `01_pipeline.png` | 整条前向链路，红框里是手工复算并校验的部分 |
| `02_mechanism.png` | 单个头：原始打分 vs softmax 后的权重 |
| `03_heads_grid.png` | 6 × 12 个注意力矩阵，每格按自身最大值归一化 |
| `04_layer_evolution.png` | `[CLS]` 的注意力（多头平均）随层演化 |
| `05_word_importance.png` | 词级归因：最后一层 vs rollout |
| `heatmap.png` | 旧版单行词重要性热力图 |

`output/` 已被 git 忽略——这些图每次运行都会重新生成。

### 已知问题与说明

- **每次 `from_pretrained` 都会访问 Hugging Face**，即使权重已在缓存里。网络受限时，每个元数据文件
  （tokenizer 配置、模型配置……）要重试 5 次，每次连接超时 10 s，退避 1→2→4→8 s，单个文件约 65 秒，
  几个文件加起来冷启动要白等两三分钟，最后才回落到缓存。`web_app.py` 检测到缓存完整会自动切离线模式
  （`--online` 可强制覆盖）；另外两个入口请自行设置：
  ```powershell
  $env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
  ```
- **OpenMP 重复加载。** Anaconda base 环境自带一份 Intel MKL，再导入 PyTorch 就会崩在
  `OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized`。
  `utils/model_loader.py` 在 import torch 之前设了 `KMP_DUPLICATE_LIB_OK=TRUE` 绕过它。这是应急开关，
  不是修复——它原则上可能掩盖真实的 OpenMP 问题，干净虚拟环境才是正解。
- **注意力 ≠ 解释。** 把第 3–7 步的数值全部摊开，正是为了让结论站得住：被验证的是"报出来的权重就是模型
  真算出来的权重"，而不是"这些权重证成了这个预测"。第 9 步特意把另一种偏好不同的归因摆在旁边对照。

### 参考资料

- Sanh et al., *DistilBERT, a distilled version of BERT* (2019)
- Abnar & Zuidema, *Quantifying Attention Flow in Transformers* (2020) — attention rollout
- Jain & Wallace, *Attention is not Explanation* (2019)；Wiegreffe & Pinter, *Attention is not not
  Explanation* (2019)
