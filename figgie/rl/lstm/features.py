"""三组输入特征（玩家相关的部分都按"从自己开始"的相对席位排列）：

1. 原始数据：手牌、现金、剩余时间、盘口（价格与挂单人）、各花色最近成交价、
   各玩家张数与现金、以及"自上次决策以来"的新事件增量（每人每花色的净买入、最高买价、最低卖价）。
2. 算法特征：BeliefTracker 的实时后验（12 种牌堆）、目标概率、牌价值、报价信号、暴露的牌、
   每个对手见过的最高买价/最低卖价、累计净买入。
3. 自身状态：开局手牌、自己正挂着的买卖价。
"""
from __future__ import annotations

import numpy as np

from figgie.agents.base import GameStartInfo
from figgie.agents.belief import BeliefTracker
from figgie.engine.observation import Observation
from figgie.engine.types import Side, Suit

P = 30.0  # 价格归一化


def obs_dim(n: int) -> int:
    raw = 6 + 4 * (4 + 2 * n) + 4 + 2 * n + 3 * n * 4
    algo = 12 + 4 + 4 + 4 + 4 + 2 * (n - 1) * 4 + n * 4
    own = 4 + 8
    return raw + algo + own


class Encoder:
    def __init__(self, num_players: int) -> None:
        self.n = num_players
        self.tracker: BeliefTracker | None = None
        self.flow = np.zeros((num_players, 4), dtype=np.float32)
        self._seen = 0
        self.initial: tuple[int, ...] = (0, 0, 0, 0)
        self.start_chips = 350.0
        self.delta_slice = slice(0, 0)

    def reset(self, info: GameStartInfo) -> None:
        self.tracker = BeliefTracker(info.seat, info.hand, info.num_players, info.cfg.pot)
        self.flow[:] = 0
        self._seen = 0
        self.initial = tuple(info.hand)
        self.start_chips = float(info.cfg.starting_chips)

    def encode(self, obs: Observation) -> np.ndarray:
        assert self.tracker is not None
        n, me = self.n, obs.seat
        rel = lambda p: (p - me) % n  # noqa: E731
        order = [(me + k) % n for k in range(n)]
        # 新事件 → 本步增量 + 累计净买入
        delta = np.zeros((3, n, 4), dtype=np.float32)
        last = [None] * 4
        for e in obs.events[self._seen:]:
            if e.kind == "trade":
                delta[0, rel(e.player), e.suit] += 1
                delta[0, rel(e.other), e.suit] -= 1
                self.flow[e.player][e.suit] += 1
                self.flow[e.other][e.suit] -= 1
            elif e.kind == "quote" and e.side == Side.BID:
                delta[1, rel(e.player), e.suit] = max(delta[1, rel(e.player), e.suit], e.price / P)
            elif e.kind == "quote" and e.side == Side.OFFER:
                delta[2, rel(e.player), e.suit] = max(delta[2, rel(e.player), e.suit], max(0.0, 1 - e.price / P))
        self._seen = len(obs.events)
        delta[0] = np.clip(delta[0], -3, 3) / 3
        self.tracker.update(obs.events)
        for e in reversed(obs.events):
            if e.kind == "trade" and last[e.suit] is None:
                last[e.suit] = e.price

        x: list[float] = [h / 10 for h in obs.hand]
        x += [obs.chips[me] / self.start_chips, (obs.num_ticks - obs.tick) / max(1, obs.num_ticks)]
        for s in Suit:
            b, o = obs.bids[s], obs.offers[s]
            x += [b.price / P if b else 0.0, o.price / P if o else 0.0, float(b is not None), float(o is not None)]
            x += [float(b is not None and rel(b.player) == k) for k in range(n)]
            x += [float(o is not None and rel(o.player) == k) for k in range(n)]
        x += [(last[s] or 0) / P for s in Suit]
        x += [obs.card_counts[p] / 10 for p in order]
        x += [obs.chips[p] / self.start_chips for p in order]
        start = len(x)
        x += delta.reshape(-1).tolist()
        self.delta_slice = slice(start, len(x))
        # 算法特征
        t = self.tracker
        x += t.posterior() + t.goal_probs() + [v / 25 for v in t.card_values()]
        x += [float(np.clip(f / 50, -2, 2)) for f in t.flow_scores()]
        x += [r / 10 for r in t.revealed]
        for p in order[1:]:
            x += [min(t.best_bid[p][s], P) / P for s in Suit]
        for p in order[1:]:
            x += [max(0.0, 1 - t.best_offer[p][s] / P) if t.best_offer[p][s] is not None else 0.0 for s in Suit]
        for p in order:
            x += (np.clip(self.flow[p], -5, 5) / 5).tolist()
        # 自身状态
        x += [h / 10 for h in self.initial]
        for s in Suit:
            b, o = obs.bids[s], obs.offers[s]
            x += [b.price / P if b and b.player == me else 0.0, o.price / P if o and o.player == me else 0.0]
        return np.asarray(x, dtype=np.float32)
