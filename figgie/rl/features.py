"""把私有观测编码成定长向量。玩家相关特征按"从自己开始"的相对席位排列。"""
from __future__ import annotations

import numpy as np

from figgie.agents.base import GameStartInfo
from figgie.agents.belief import card_values, goal_probs, posterior
from figgie.engine.observation import Observation
from figgie.engine.types import Suit

PRICE_SCALE = 30.0


def obs_dim(num_players: int) -> int:
    # 手牌4 + 现金1 + 时间1 + 盘口28 + 张数n + 现金n + 净买入4n + 后验4 + 牌价值4
    return 4 + 1 + 1 + 28 + num_players * 6 + 8


class FeatureEncoder:
    def __init__(self, num_players: int) -> None:
        self.n = num_players
        self.flow = np.zeros((num_players, 4), dtype=np.float32)  # 各玩家各花色净买入（绝对席位）
        self._seen = 0
        self.gp = [0.25] * 4
        self.vals = [0.0] * 4
        self.start_chips = 350.0

    def reset(self, info: GameStartInfo) -> None:
        self.flow[:] = 0
        self._seen = 0
        post = posterior(info.hand)
        self.gp = goal_probs(post)
        self.vals = card_values(post, info.cfg.pot)
        self.start_chips = float(info.cfg.starting_chips)

    def encode(self, obs: Observation) -> np.ndarray:
        for e in obs.events[self._seen:]:  # 增量读取新事件
            if e.kind == "trade":
                self.flow[e.player][e.suit] += 1
                self.flow[e.other][e.suit] -= 1
        self._seen = len(obs.events)
        me = obs.seat
        order = [(me + k) % self.n for k in range(self.n)]
        x: list[float] = [h / 10 for h in obs.hand]
        x.append(obs.chips[me] / self.start_chips)
        x.append((obs.num_ticks - obs.tick) / max(1, obs.num_ticks))
        last_prices = self._last_prices(obs)
        for s in Suit:
            b, o = obs.bids[s], obs.offers[s]
            x += [b.price / PRICE_SCALE if b else 0.0, float(b is not None), float(b is not None and b.player == me),
                  o.price / PRICE_SCALE if o else 0.0, float(o is not None), float(o is not None and o.player == me),
                  (last_prices[s] or 0) / PRICE_SCALE]
        x += [obs.card_counts[p] / 10 for p in order]
        x += [obs.chips[p] / self.start_chips for p in order]
        for p in order:
            x += list(self.flow[p] / 5)
        x += list(self.gp)
        x += [v / 25 for v in self.vals]
        return np.asarray(x, dtype=np.float32)

    def _last_prices(self, obs: Observation) -> list[int | None]:
        out: list[int | None] = [None] * 4
        for e in reversed(obs.events):
            if e.kind == "trade" and out[e.suit] is None:
                out[e.suit] = e.price
                if all(v is not None for v in out):
                    break
        return out
