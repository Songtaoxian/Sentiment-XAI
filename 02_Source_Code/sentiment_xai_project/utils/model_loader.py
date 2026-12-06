"""模型生命周期、缓存完整性校验与离线模式管理。"""

import os
import threading
from typing import Optional, Tuple

# Anaconda base 同时自带多份 OpenMP 时会报 "libiomp5md.dll already initialized"，
# 在 import torch 之前放行即可（Windows 上常见的环境冲突，不影响数值结果）。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DEFAULT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_TOKENIZER_FILES = ("tokenizer_config.json", "vocab.txt", "tokenizer.json")


class SentimentModelManager:
    """负责预训练情感模型的缓存检测、离线切换与线程安全懒加载。"""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        force_online: bool = False,
        cache_root: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.force_online = force_online
        self._cache_root = cache_root
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self.offline_mode: str = self.enable_offline_if_cached()

    @property
    def cache_dir(self) -> str:
        """返回 Hugging Face hub 缓存目录（尊重 HUGGINGFACE_HUB_CACHE / HF_HOME）。"""
        if self._cache_root:
            return self._cache_root
        if os.environ.get("HUGGINGFACE_HUB_CACHE"):
            return os.environ["HUGGINGFACE_HUB_CACHE"]
        if os.environ.get("HF_HOME"):
            return os.path.join(os.environ["HF_HOME"], "hub")
        return os.path.join(os.path.expanduser("~/.cache"), "huggingface", "hub")

    def is_cached(self) -> bool:
        """检查本地缓存中是否存在完整的模型快照（config + 权重 + tokenizer 齐全）。"""
        repo = os.path.join(
            self.cache_dir, "models--" + self.model_name.replace("/", "--")
        )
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

    def enable_offline_if_cached(self) -> str:
        """本地缓存完整时自动切到离线模式，避免每次启动反复探活 huggingface.co。"""
        if (
            os.environ.get("HF_HUB_OFFLINE") == "1"
            or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        ):
            self.offline_mode = "imposed"
            return self.offline_mode
        if self.force_online:
            self.offline_mode = "online"
            return self.offline_mode
        if self.is_cached():
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            self.offline_mode = "cached"
            return self.offline_mode
        self.offline_mode = "first-run"
        return self.offline_mode

    def set_loaded(self, model, tokenizer) -> None:
        """注入已加载的模型与分词器（便于单元测试或复用已有实例）。"""
        with self._lock:
            self._model = model
            self._tokenizer = tokenizer

    def load(self) -> Tuple[object, object]:
        """线程安全地返回 (model, tokenizer)，进程内仅加载一次。"""
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer

        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return self._model, self._tokenizer

            offline_state = self.enable_offline_if_cached()
            local_only = offline_state in ("imposed", "cached")

            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name, local_files_only=local_only
                )
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name,
                    output_attentions=True,  # 必须开启，返回注意力权重
                    local_files_only=local_only,
                )
            except OSError as exc:
                if not local_only:
                    raise OSError(
                        f"无法从 Hugging Face 下载模型 '{self.model_name}'。"
                        "若当前网络访问 huggingface.co 受限，可先设置环境变量 "
                        "HF_ENDPOINT=https://hf-mirror.com 后重试。"
                    ) from exc
                raise

            model.eval()
            self._model = model
            self._tokenizer = tokenizer
            return self._model, self._tokenizer


# ----------------------------------------------------------------------
# 向后兼容的函数式薄包装
# ----------------------------------------------------------------------
def hf_cache_dir() -> str:
    return SentimentModelManager().cache_dir


def model_is_cached(
    model_name: str = DEFAULT_MODEL_NAME, cache_root: Optional[str] = None
) -> bool:
    return SentimentModelManager(model_name=model_name, cache_root=cache_root).is_cached()


def enable_offline_if_cached(
    model_name: str = DEFAULT_MODEL_NAME, force_online: bool = False
) -> str:
    return SentimentModelManager(
        model_name=model_name, force_online=force_online
    ).enable_offline_if_cached()


def load_model(model_name: str = DEFAULT_MODEL_NAME, force_online: bool = False):
    return SentimentModelManager(
        model_name=model_name, force_online=force_online
    ).load()
