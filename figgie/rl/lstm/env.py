"""v3 环境：分花色动作；info 里给辅助任务的标签（真实牌堆编号、对手当前手牌）。
标签只用于训练时的辅助损失，绝不进入观测。"""
from __future__ import annotations

import random

import numpy as np

from figgie.agents.registry import get_spec, make_agent
from figgie.engine.deck import all_deck_configs
from figgie.engine.game import Game
from figgie.engine.types import GameConfig

from ..env import _External
from .actions import N_SUB, action_mask, decode
from .features import Encoder, obs_dim

# 对手池：以实时信念的 bayes 为主，也放入旧版 bot 和 v2 模型（rl_ppo，可用时）
DEFAULT_POOL = {"bayes": 0.3, "long_suit": 0.15, "market_maker": 0.15, "sniper": 0.1,
                "bayes_static": 0.1, "random": 0.05, "rl_ppo": 0.15}
_DECKS = all_deck_configs()


class LSTMEnv:
    def __init__(self, opponents: list[str] | None = None, cfg: GameConfig = GameConfig(), decision_ticks: int = 2,
                 shaping: bool = True, seed: int = 0, pool: dict[str, float] | None = None) -> None:
        self.opponents = opponents
        self.cfg = cfg
        self.decision_ticks = decision_ticks
        self.shaping = shaping
        pool = pool or DEFAULT_POOL
        self.pool = {k: w for k, w in pool.items() if get_spec(k).available()}
        self.rng = random.Random(seed)
        self.encoder = Encoder(cfg.num_players)
        self.observation_size = obs_dim(cfg.num_players)
        self.n_sub = N_SUB

    def _values(self) -> list[float]:
        assert self.encoder.tracker is not None
        return self.encoder.tracker.card_values()

    def _info(self) -> dict:
        n = self.cfg.num_players
        opp = np.array([self.game.market.hands[p] for p in range(1, n)], dtype=np.float32)
        return {"mask": action_mask(self._obs, self._values()), "deck": _DECKS.index(self.game.deck), "opp_hands": opp}

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng.seed(seed)
        n = self.cfg.num_players
        if self.opponents:
            names = list(self.opponents)
        else:
            names = self.rng.choices(list(self.pool), weights=list(self.pool.values()), k=n - 1)
        self.ext = _External()
        agents = [self.ext] + [make_agent(nm, seed=self.rng.randrange(1 << 30)) for nm in names]
        self.game = Game(agents, self.cfg, seed=self.rng.randrange(1 << 30), rotation=self.rng.randrange(n),
                         names=["rl"] + names)
        assert self.ext.info is not None
        self.encoder.reset(self.ext.info)
        self._obs = self.game.observe(0)
        x = self.encoder.encode(self._obs)
        self._last_value = float(self.cfg.starting_chips)  # 塑形奖励总和恰为 pnl/100
        return x, self._info()

    def step(self, subs) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.ext.next = decode(subs, self._obs, self._values())
        for _ in range(self.decision_ticks):
            self.game.step()
            if self.game.done:
                break
        self._obs = self.game.observe(0)
        x = self.encoder.encode(self._obs)
        info = self._info()
        if self.game.done:
            s = self.game.finish().settlement
            reward = (s.final_chips[0] - self._last_value) / 100 if self.shaping else s.pnl[0] / 100
            info["pnl"] = s.pnl[0]
            return x, reward, True, False, info
        reward = 0.0
        if self.shaping:  # 盯市价值（现金 + 手牌 × 实时牌价值）的变化
            v = self._obs.chips[0] + sum(h * val for h, val in zip(self._obs.hand, self._values()))
            reward, self._last_value = (v - self._last_value) / 100, v
        return x, reward, False, False, info
