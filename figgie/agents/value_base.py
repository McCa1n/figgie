"""基于牌价值估计的 bot 共用逻辑（bayes / market_maker / sniper）。

默认用 BeliefTracker 随公开事件实时更新信念（报价、成交、暴露的牌）；dynamic=False 时只用开局手牌。
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from figgie.engine.observation import Observation
from figgie.engine.types import Action, Bid, Offer, Suit

from .base import Agent, GameStartInfo
from .belief import BeliefTracker, card_values, goal_probs, posterior


class ValueAgent(Agent):
    def __init__(self, seed: int | None = None, dynamic: bool = True) -> None:
        super().__init__(seed)
        self.dynamic = dynamic
        self.tracker: BeliefTracker | None = None
        self.post: list[float] = []
        self.values: list[float] = [0.0] * 4
        self.initial_hand: tuple[int, ...] = (0, 0, 0, 0)

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        self.initial_hand = tuple(info.hand)
        self.post = posterior(info.hand)
        self.values = card_values(self.post, info.cfg.pot)
        if self.dynamic:
            self.tracker = BeliefTracker(info.seat, info.hand, info.num_players, info.cfg.pot)

    def refresh(self, obs: Observation) -> None:
        """每拍先调用：有新证据就更新后验和牌价值。"""
        if self.tracker is not None and self.tracker.update(obs.events):
            self.post = self.tracker.posterior()
            self.values = self.tracker.card_values()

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
