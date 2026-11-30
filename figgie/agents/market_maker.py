"""market_maker：围绕估值做市赚价差，按持仓变化倾斜报价，不主动吃单。"""
from __future__ import annotations

from figgie.engine.observation import Observation
from figgie.engine.types import Action, Suit

from .registry import register
from .value_base import ValueAgent


@register("market_maker")
class MarketMakerAgent(ValueAgent):
    name = "market_maker"

    def __init__(self, seed: int | None = None, edge: float = 4.0, skew: float = 1.0) -> None:
        super().__init__(seed)
        self.edge = edge
        self.skew = skew  # 每多持有一张，报价整体下移 skew

    def act(self, obs: Observation) -> list[Action]:
        self.refresh(obs)
        shift = [-self.skew * (obs.hand[s] - self.initial_hand[s]) for s in Suit]
        return self.quote_actions(obs, self.edge, shift)
