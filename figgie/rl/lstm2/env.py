"""LSTM v2 环境：EV 边际价值动作锚点 + 按手牌 EV 盯市塑形 + 联赛对手池。"""
from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from figgie.agents.base import Agent
from figgie.agents.ev import EVResult
from figgie.agents.registry import get_spec, make_agent
from figgie.engine.deck import all_deck_configs
from figgie.engine.game import Game
from figgie.engine.types import GameConfig

from ..env import _External
from .actions import N_SUB, action_mask, decode
from .agent import LSTM2Agent
from .features import Encoder2, obs_dim2

DEFAULT_BASE_POOL: dict[str, float] = {
    "bayes": 0.12,
    "ev_bot": 0.12,
    "gbdt": 0.10,
    "long_suit": 0.06,
    "market_maker": 0.05,
    "sniper": 0.03,
    "random": 0.02,
    "rl_lstm": 0.15,
}
_DECKS = all_deck_configs()


def build_league_pool(
    snapshots: Sequence[str | Path] = (),
    base_pool: dict[str, float] | None = None,
    snap_weight: float = 0.35,
) -> dict[str, float]:
    """按给定基础池和历史快照构造归一化对手采样权重。"""
    base = base_pool or DEFAULT_BASE_POOL
    avail_base = {k: w for k, w in base.items() if _agent_available(k)}
    snaps = [f"snap:{s}" for s in snapshots if Path(s).exists()]
    if not snaps:
        tot = sum(avail_base.values())
        return {k: w / tot for k, w in avail_base.items()} if tot > 0 else {"random": 1.0}
    base_sum = sum(avail_base.values())
    out: dict[str, float] = {}
    if base_sum > 0:
        for k, w in avail_base.items():
            out[k] = (1.0 - snap_weight) * (w / base_sum)
        per_snap = snap_weight / len(snaps)
    else:
        per_snap = 1.0 / len(snaps)
    for s in snaps:
        out[s] = per_snap
    return out


def _agent_available(name: str) -> bool:
    if name.startswith("snap:"):
        return Path(name[5:]).exists()
    try:
        return bool(get_spec(name).available())
    except Exception:
        return False


def _make_opponent(name: str, seed: int) -> Agent:
    if name.startswith("snap:"):
        return LSTM2Agent(seed=seed, model_path=name[5:], greedy=False)
    return make_agent(name, seed=seed)


class LSTM2Env:
    def __init__(
        self,
        opponents: list[str] | None = None,
        cfg: GameConfig = GameConfig(),
        decision_ticks: int = 2,
        shaping: bool = True,
        seed: int = 0,
        pool: dict[str, float] | None = None,
        goal_source: str = "tracker",
        goal_model_path: str | None = None,
    ) -> None:
        self.opponents = opponents
        self.cfg = cfg
        self.decision_ticks = decision_ticks
        self.shaping = shaping
        self.rng = random.Random(seed)
        self.encoder = Encoder2(cfg.num_players, goal_source=goal_source, goal_model_path=goal_model_path)
        self.observation_size = obs_dim2(cfg.num_players)
        self.n_sub = N_SUB
        self.pool: dict[str, float] = {}
        self.set_pool(pool or DEFAULT_BASE_POOL)
        self._ev: EVResult | None = None

    def set_pool(self, pool: dict[str, float]) -> None:
        filtered = {k: float(w) for k, w in pool.items() if w > 0 and _agent_available(k)}
        if not filtered:
            filtered = {"random": 1.0}
        self.pool = filtered

    def _info(self) -> dict:
        assert self._ev is not None
        n = self.cfg.num_players
        opp = np.array([self.game.market.hands[p] for p in range(1, n)], dtype=np.float32)
        return {
            "mask": action_mask(self._obs, self._ev.mv_buy, self._ev.mv_sell),
            "deck": _DECKS.index(self.game.deck),
            "opp_hands": opp,
        }

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng.seed(seed)
        n = self.cfg.num_players
        if self.opponents:
            names = list(self.opponents)
        else:
            names = self.rng.choices(list(self.pool), weights=list(self.pool.values()), k=n - 1)
        self.ext = _External()
        agents = [self.ext] + [_make_opponent(nm, seed=self.rng.randrange(1 << 30)) for nm in names]
        self.game = Game(
            agents, self.cfg, seed=self.rng.randrange(1 << 30), rotation=self.rng.randrange(n),
            names=["rl"] + names,
        )
        assert self.ext.info is not None
        self.encoder.reset(self.ext.info)
        self._obs = self.game.observe(0)
        x, self._ev = self.encoder.encode_with_ev(self._obs)
        self._last_value = float(self.cfg.starting_chips)  # 塑形奖励总和恰为 pnl/100
        return x, self._info()

    def step(self, subs) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self._ev is not None
        self.ext.next = decode(subs, self._obs, self._ev.mv_buy, self._ev.mv_sell)
        for _ in range(self.decision_ticks):
            self.game.step()
            if self.game.done:
                break
        self._obs = self.game.observe(0)
        x, self._ev = self.encoder.encode_with_ev(self._obs)
        info = self._info()
        if self.game.done:
            s = self.game.finish().settlement
            reward = (s.final_chips[0] - self._last_value) / 100.0 if self.shaping else s.pnl[0] / 100.0
            info["pnl"] = s.pnl[0]
            return x, reward, True, False, info
        reward = 0.0
        if self.shaping:  # 盯市价值 = 现金 + 考虑多数奖金后的手牌 EV
            v = self._obs.chips[0] + self._ev.hand_value
            reward, self._last_value = (v - self._last_value) / 100.0, v
        return x, reward, False, False, info
