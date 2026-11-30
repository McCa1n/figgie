"""单智能体环境（Gymnasium 风格接口）：RL 坐 0 号席位，其余席位从 bot 池抽取。"""
from __future__ import annotations

import random

import numpy as np

from figgie.agents.base import Agent
from figgie.agents.registry import make_agent
from figgie.engine.game import Game
from figgie.engine.observation import Observation
from figgie.engine.types import Action, GameConfig

from .actions import N_ACTIONS, action_mask, decode
from .features import FeatureEncoder, obs_dim

DEFAULT_POOL = {"bayes": 0.3, "market_maker": 0.2, "sniper": 0.2, "long_suit": 0.2, "random": 0.1}


class _External(Agent):
    """由环境控制的席位：act 返回环境设好的动作后清空。"""
    name = "rl"

    def __init__(self) -> None:
        super().__init__()
        self.next: list[Action] = []

    def act(self, obs: Observation) -> list[Action]:
        out, self.next = self.next, []
        return out


class FiggieEnv:
    def __init__(self, opponents: list[str] | None = None, cfg: GameConfig = GameConfig(), decision_ticks: int = 2,
                 shaping: bool = False, seed: int = 0, pool: dict[str, float] | None = None) -> None:
        self.opponents = opponents
        self.cfg = cfg
        self.decision_ticks = decision_ticks
        self.shaping = shaping
        self.pool = pool or DEFAULT_POOL
        self.rng = random.Random(seed)
        self.encoder = FeatureEncoder(cfg.num_players)
        self.observation_size = obs_dim(cfg.num_players)
        self.n_actions = N_ACTIONS

    def _value(self, obs: Observation) -> float:
        """盯市价值：现金 + 手牌 × 牌价值（用于可选的奖励塑形）。"""
        return obs.chips[0] + sum(h * v for h, v in zip(obs.hand, self.encoder.vals))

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
        # 塑形奖励的初值取起始筹码，这样整局奖励之和恰为 pnl/100
        self._last_value = float(self.cfg.starting_chips)
        return self.encoder.encode(self._obs), {"mask": action_mask(self._obs, self.encoder.vals)}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.ext.next = decode(int(action), self._obs, self.encoder.vals)
        for _ in range(self.decision_ticks):
            self.game.step()
            if self.game.done:
                break
        self._obs = self.game.observe(0)
        x = self.encoder.encode(self._obs)
        info: dict = {"mask": action_mask(self._obs, self.encoder.vals)}
        if self.game.done:
            rec = self.game.finish()
            pnl = rec.settlement.pnl[0]
            final = rec.settlement.final_chips[0]
            reward = (final - self._last_value) / 100 if self.shaping else pnl / 100
            info["pnl"] = pnl
            return x, reward, True, False, info
        reward = 0.0
        if self.shaping:
            v = self._value(self._obs)
            reward, self._last_value = (v - self._last_value) / 100, v
        return x, reward, False, False, info
