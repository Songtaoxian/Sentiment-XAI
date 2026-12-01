import os

# Anaconda base 同时自带多份 OpenMP 时会报 "libiomp5md.dll already initialized"，
# 在 import torch 之前放行即可（Windows 上常见的环境冲突，不影响数值结果）。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from transformers import AutoTokenizer, AutoModelForSequenceClassification

def load_model():
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        output_attentions=True  # 必须开启，返回注意力权重
    )
    model.eval()
    return model, tokenizer
