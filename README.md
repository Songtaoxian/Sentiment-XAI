# Team 8 — Sentiment Analysis + XAI Attention Visualizer

A small, self-contained demo of **explainable sentiment classification**: it predicts the
sentiment of an English review and then explains *why*, using the attention weights of a
fine-tuned DistilBERT.

## What it does

For every input sentence the pipeline returns:

1. **Prediction + confidence** — label and softmax probability.
2. **Word-level importance** — the `[CLS]` token's attention over every position in the last
   transformer layer, averaged across heads, with WordPiece sub-tokens (`##xx`) merged back
   into whole words and scores normalised to `[0, 1]`.
3. **Two visualisations** — coloured terminal output (red / yellow / green by importance) and a
   heatmap written to `output/heatmap.png`.

## Model

`distilbert-base-uncased-finetuned-sst-2-english`, loaded with `output_attentions=True`.
The model runs on **English** text only — Chinese input will produce meaningless results.

## Project structure

```
02_Source_Code/sentiment_xai_project/
├── main.py                 # CLI entry point: interactive loop
├── streamlit_app.py        # Web UI (same utils, different front end)
├── requirements.txt
└── utils/
    ├── model_loader.py     # loads the model + tokenizer
    ├── explain.py          # forward pass, attention extraction, subword merge
    └── visualizer.py       # coloured terminal print + heatmap
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

python -m pip install -r requirements.txt
python -m pip install colorama  # imported by utils/visualizer.py, not pinned in requirements.txt
```

## Run

```bash
cd 02_Source_Code/sentiment_xai_project
python main.py
```

Type a review, press Enter, read the prediction and the highlighted words. Type `quit` to exit.

Web version:

```bash
streamlit run streamlit_app.py
```

## Notes and known issues

- **Hugging Face is contacted on every `from_pretrained` call**, even when the weights are
  already cached. On a restricted network this surfaces as
  `httpcore.ConnectTimeout [WinError 10060]`. Work around it with:
  ```powershell
  $env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
  ```
- **Duplicate OpenMP runtime.** If PyTorch is installed into a conda environment that already
  ships Intel MKL, two copies of `libiomp5md.dll` get loaded and the process aborts with
  `OMP: Error #15`. Prefer a clean venv (or a non-conda interpreter) instead of setting the
  risky `KMP_DUPLICATE_LIB_OK=TRUE` escape hatch.
- `main.py` must be launched from the project root, otherwise
  `from utils.* import ...` fails with `ModuleNotFoundError`.
