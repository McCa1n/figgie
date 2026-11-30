"""基于牌价值估计的 bot 共用逻辑（bayes / market_maker / sniper）。

v1 只用开局手牌推断（spec §8）；读取对手报价/成交来更新信念是之后的优化点。
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from figgie.engine.observation import Observation
from figgie.engine.types import Action, Bid, Offer, Suit

from .base import Agent, GameStartInfo
from .belief import card_values, goal_probs, posterior


class ValueAgent(Agent):
    def __init__(self, seed: int | None = None) -> None:
        super().__init__(seed)
        self.post: list[float] = []
        self.values: list[float] = [0.0] * 4
        self.initial_hand: tuple[int, ...] = (0, 0, 0, 0)

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        self.initial_hand = tuple(info.hand)
        self.post = posterior(info.hand)
        self.values = card_values(self.post, info.cfg.pot)

    def belief(self) -> list[float] | None:
        return goal_probs(self.post) if self.post else None

    def take_action(self, obs: Observation, edge: float) -> Action | None:
        """找最划算的一笔吃单：对手卖价 ≤ v−edge 就买，对手买价 ≥ v+edge 就卖。"""
        me, best, best_gain = obs.seat, None, 0.0
        for s in Suit:
            v = self.values[s]
            off, bid = obs.offers[s], obs.bids[s]
            if off is not None and off.player != me and off.price <= v - edge and off.price <= obs.chips[me]:
                gain = v - off.price
                if gain > best_gain:
                    best, best_gain = Bid(s, off.price, ioc=True), gain
            if bid is not None and bid.player != me and obs.hand[s] > 0 and bid.price >= v + edge:
                gain = bid.price - v
                if gain > best_gain:
                    best, best_gain = Offer(s, bid.price, ioc=True), gain
        return best

    def quote_actions(self, obs: Observation, edge: float, shift: Sequence[float] = (0, 0, 0, 0)) -> list[Action]:
        """围绕估值双边挂单；只在能改善最优价、不交叉、且自己不是该侧最优时才挂。"""
        me, acts = obs.seat, []
        for s in Suit:
            v = self.values[s] + shift[s]
            bid, off = obs.bids[s], obs.offers[s]
            b = math.floor(v - edge)
            if 1 <= b <= obs.chips[me] and not (bid is not None and bid.player == me):
                if (bid is None or b > bid.price) and (off is None or b < off.price):
                    acts.append(Bid(s, b))
            a = max(1, math.ceil(v + edge))
            if obs.hand[s] > 0 and not (off is not None and off.player == me):
                if (off is None or a < off.price) and (bid is None or a > bid.price):
                    acts.append(Offer(s, a))
        return acts
