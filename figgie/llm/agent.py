"""qwen_llm：用 Hugging Face 上的 Qwen3-1.7B 靠提示词上桌（零样本）。"""
from __future__ import annotations

from figgie.agents.base import Agent, GameStartInfo
from figgie.agents.belief import goal_probs, posterior
from figgie.engine.observation import Observation
from figgie.engine.types import Action

from .backend import DEFAULT_MODEL, LLMBackend, TransformersBackend
from .parse import parse_actions
from .prompt import build_messages

MAX_ACTIONS = 3


class LLMAgent(Agent):
    name = "qwen_llm"
    measured_latency = True  # 想得慢就真的慢：延迟按实测推理耗时折算

    def __init__(self, seed: int | None = None, backend: LLMBackend | None = None, model_name: str = DEFAULT_MODEL,
                 hint: bool = False, min_interval_ticks: int = 4) -> None:
        super().__init__(seed)
        self.backend = backend or TransformersBackend(model_name)
        self.hint = hint
        self.min_interval_ticks = min_interval_ticks
        self.calls = 0
        self.parse_failures = 0
        self.rejections = 0
        self._seen_rejections = 0
        self._last_call = -10**9
        self._goal_hint: list[float] | None = None
        self.names: tuple[str, ...] = ()

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        self.names = info.names
        self._goal_hint = goal_probs(posterior(info.hand)) if self.hint else None

    def act(self, obs: Observation) -> list[Action]:
        self.rejections += len(obs.rejections) - self._seen_rejections
        self._seen_rejections = len(obs.rejections)
        if obs.tick - self._last_call < self.min_interval_ticks:
            return []
        self._last_call = obs.tick
        self.calls += 1
        text = self.backend.generate(build_messages(obs, self.names, self._goal_hint))
        actions, ok = parse_actions(text)
        if not ok:
            self.parse_failures += 1
        return actions[:MAX_ACTIONS]

    def stats(self) -> dict:
        return {"calls": self.calls, "parse_failures": self.parse_failures}
