"""LLM 后端：可替换。v1 只实现 transformers（CPU）；测试用 FakeBackend。"""
from __future__ import annotations

import threading
from typing import Protocol

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"


class LLMBackend(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> str: ...


class FakeBackend:
    """按顺序循环返回预设回复。"""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.i = 0

    def generate(self, messages: list[dict[str, str]]) -> str:
        r = self.replies[self.i % len(self.replies)]
        self.i += 1
        return r


# 同一模型只加载一次（一桌多个 LLM 席位时共享权重）
_CACHE: dict[tuple[str, str], tuple[object, object]] = {}
_LOAD_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()  # 共享模型和分词器不能被两个线程同时用


def weights_cached(model_name: str = DEFAULT_MODEL) -> bool:
    """权重是否已在本地 Hugging Face 缓存里（不联网）。"""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(model_name, "config.json"), str)


class TransformersBackend:
    def __init__(self, model_name: str = DEFAULT_MODEL, max_new_tokens: int = 96, dtype: str = "auto",
                 local_files_only: bool = True) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.dtype = dtype
        self.local_files_only = local_files_only  # 默认只用本地缓存；下载只在 smoke 命令里显式进行
        self._gen_lock = _GEN_LOCK

    def _load(self) -> tuple[object, object]:
        key = (self.model_name, self.dtype)
        with _LOAD_LOCK:
            if key not in _CACHE:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                torch_dtype = {"auto": "auto", "float32": torch.float32, "bfloat16": torch.bfloat16}[self.dtype]
                tok = AutoTokenizer.from_pretrained(self.model_name, local_files_only=self.local_files_only)
                model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=torch_dtype,
                                                             local_files_only=self.local_files_only)
                model.eval()
                _CACHE[key] = (tok, model)
            return _CACHE[key]

    def generate(self, messages: list[dict[str, str]]) -> str:
        import torch

        tok, model = self._load()
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,  # type: ignore[attr-defined]
                                       enable_thinking=False)
        inputs = tok(text, return_tensors="pt")  # type: ignore[operator]
        with self._gen_lock, torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)  # type: ignore[attr-defined]
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)  # type: ignore[attr-defined]
