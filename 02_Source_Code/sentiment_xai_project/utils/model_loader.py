import os

# Anaconda base 同时自带多份 OpenMP 时会报 "libiomp5md.dll already initialized"，
# 在 import torch 之前放行即可（Windows 上常见的环境冲突，不影响数值结果）。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DEFAULT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_TOKENIZER_FILES = ("tokenizer_config.json", "vocab.txt", "tokenizer.json")


def hf_cache_dir():
    """返回 Hugging Face hub 缓存目录（尊重 HUGGINGFACE_HUB_CACHE / HF_HOME）。"""
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return os.environ["HUGGINGFACE_HUB_CACHE"]
    if os.environ.get("HF_HOME"):
        return os.path.join(os.environ["HF_HOME"], "hub")
    return os.path.join(os.path.expanduser("~/.cache"), "huggingface", "hub")


def model_is_cached(model_name=DEFAULT_MODEL_NAME, cache_root=None):
    """检查本地缓存中是否存在完整的模型快照（避免残缺下载被误判为已缓存）。"""
    root = cache_root or hf_cache_dir()
    repo = os.path.join(root, "models--" + model_name.replace("/", "--"))
    snaps = os.path.join(repo, "snapshots")
    if not os.path.isdir(snaps):
        return False

    for entry in os.listdir(snaps):
        snap_dir = os.path.join(snaps, entry)
        if not os.path.isdir(snap_dir):
            continue
        has_config = os.path.isfile(os.path.join(snap_dir, "config.json"))
        has_weights = any(
            os.path.isfile(os.path.join(snap_dir, wf)) for wf in _WEIGHT_FILES
        )
        has_tokenizer = any(
            os.path.isfile(os.path.join(snap_dir, tf)) for tf in _TOKENIZER_FILES
        )
        if has_config and has_weights and has_tokenizer:
            return True
    return False


def enable_offline_if_cached(model_name=DEFAULT_MODEL_NAME, force_online=False):
    """本地模型缓存完整时自动切到离线模式，避免每次启动反复探活 huggingface.co。

    返回值说明：
        "imposed"   用户已通过环境变量显式指定离线模式
        "online"    调用方显式要求联网校验（如 --online）
        "cached"    检测到完整本地缓存并已切入离线模式
        "first-run" 本地尚无完整缓存，需要联网下载
    """
    if (
        os.environ.get("HF_HUB_OFFLINE") == "1"
        or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    ):
        return "imposed"
    if force_online:
        return "online"
    if model_is_cached(model_name):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        return "cached"
    return "first-run"


def load_model(model_name=DEFAULT_MODEL_NAME, force_online=False):
    """加载 DistilBERT 情感分类模型与分词器（开启注意力输出）。"""
    offline_state = enable_offline_if_cached(model_name, force_online=force_online)
    local_only = offline_state in ("imposed", "cached")

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_only
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            output_attentions=True,  # 必须开启，返回注意力权重
            local_files_only=local_only,
        )
    except OSError as exc:
        if not local_only:
            raise OSError(
                f"无法从 Hugging Face 下载模型 '{model_name}'。"
                "若当前网络访问 huggingface.co 受限，可先设置环境变量 "
                "HF_ENDPOINT=https://hf-mirror.com 后重试。"
            ) from exc
        raise

    model.eval()
    return model, tokenizer
