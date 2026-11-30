"""agent 注册表：名字 → 构造函数。新增 bot 只需新文件 + 一行注册。"""
from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass

from .base import Agent


@dataclass(frozen=True)
class AgentSpec:
    name: str
    factory: Callable[[int | None], Agent]
    slow: bool
    available: Callable[[], bool]


_REGISTRY: dict[str, AgentSpec] = {}


def _always() -> bool:
    return True


def register(name: str, *, slow: bool = False, available: Callable[[], bool] | None = None):
    """类装饰器；同名重复注册直接覆盖。"""
    def deco(cls: type[Agent]) -> type[Agent]:
        _REGISTRY[name] = AgentSpec(name, lambda seed: cls(seed=seed), slow, available or _always)
        return cls
    return deco


def register_lazy(name: str, module: str, cls: str, *, slow: bool = False,
                  available: Callable[[], bool] | None = None) -> None:
    """调用 make_agent 时才导入模块（RL/LLM 依赖较重）。"""
    def factory(seed: int | None) -> Agent:
        return getattr(importlib.import_module(module), cls)(seed=seed)
    _REGISTRY[name] = AgentSpec(name, factory, slow, available or _always)


def _ensure_loaded() -> None:
    import figgie.agents  # noqa: F401  导入包即完成内置 bot 注册


def get_spec(name: str) -> AgentSpec:
    _ensure_loaded()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown agent: {name}")
    return _REGISTRY[name]


def make_agent(name: str, seed: int | None = None) -> Agent:
    agent = get_spec(name).factory(seed)
    agent.name = name
    return agent


def list_agents() -> list[dict]:
    _ensure_loaded()
    out = []
    for s in _REGISTRY.values():
        try:
            ok = bool(s.available())
        except Exception:
            ok = False
        out.append({"name": s.name, "slow": s.slow, "available": ok})
    return out
