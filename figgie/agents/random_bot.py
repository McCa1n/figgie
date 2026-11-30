"""random：随机挂单、随机吃单，作为下限基准（"散户"）。"""
from __future__ import annotations

from figgie.engine.observation import Observation
from figgie.engine.types import Action, Bid, Offer, Suit

from .base import Agent
from .registry import register


@register("random")
class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int | None = None, p: float = 0.05, max_price: int = 25) -> None:
        super().__init__(seed)
        self.p = p              # 每拍行动概率
        self.max_price = max_price

    def act(self, obs: Observation) -> list[Action]:
        if self.rng.random() >= self.p:
            return []
        s = Suit(self.rng.randrange(4))
        kinds = ["bid", "lift"]
        if obs.hand[s] > 0:
            kinds += ["offer", "hit"]
        kind = self.rng.choice(kinds)
        price = self.rng.randint(1, self.max_price)
        off, bid = obs.offers[s], obs.bids[s]
        if kind == "lift" and off is not None and off.player != obs.seat:
            return [Bid(s, off.price, ioc=True)]
        if kind == "hit" and bid is not None and bid.player != obs.seat:
            return [Offer(s, bid.price, ioc=True)]
        if kind in ("offer", "hit"):
            return [Offer(s, price)]
        return [Bid(s, price)]
