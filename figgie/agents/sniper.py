"""sniper：只吃明显偏离估值的单（便宜就买、贵就卖），从不挂普通单。"""
from __future__ import annotations

from figgie.engine.observation import Observation
from figgie.engine.types import Action

from .registry import register
from .value_base import ValueAgent


@register("sniper")
class SniperAgent(ValueAgent):
    name = "sniper"

    def __init__(self, seed: int | None = None, threshold: float = 4.0) -> None:
        super().__init__(seed)
        self.threshold = threshold

    def act(self, obs: Observation) -> list[Action]:
        self.refresh(obs)
        take = self.take_action(obs, self.threshold)
        return [take] if take is not None else []
