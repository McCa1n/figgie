"""LSTM v2 特征编码：在 v1 特征基础上追加 EV 边际买卖价、使用中的目标概率与手牌估值（+13 维）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from figgie.agents.base import GameStartInfo
from figgie.agents.ev import EVResult, from_tracker
from figgie.agents.ev_bot import _reweight_post
from figgie.engine.observation import Observation
from figgie.ml.features import FEATURE_VERSION as GOAL_FEATURE_VERSION
from figgie.ml.features import GoalFeatureState
from figgie.ml.paths import load_goal_model

from ..lstm.features import Encoder, obs_dim

FEATURE_VERSION = "lstm2-v1"


def obs_dim2(n: int) -> int:
    return obs_dim(n) + 13


class Encoder2(Encoder):
    def __init__(
        self,
        num_players: int,
        goal_source: str = "tracker",
        goal_model_path: str | None = None,
        refresh_ticks: int = 8,
    ) -> None:
        super().__init__(num_players)
        if goal_source not in ("tracker", "gbdt"):
            raise ValueError(f"Unknown goal_source: {goal_source!r}")
        self.goal_source = goal_source
        self.goal_model_path = goal_model_path
        self.refresh_ticks = refresh_ticks
        self._feat_state: GoalFeatureState | None = None
        self._goal_model = None
        self._cached_goal: list[float] | None = None
        self._last_pred_tick: int = -refresh_ticks

    def reset(self, info: GameStartInfo) -> None:
        super().reset(info)
        self._cached_goal = None
        self._last_pred_tick = -self.refresh_ticks
        if self.goal_source == "gbdt":
            self._feat_state = GoalFeatureState(info.seat, info.hand, info.num_players, info.cfg.pot)
            if self._goal_model is None:
                bundle = load_goal_model(Path(self.goal_model_path) if self.goal_model_path else None)
                if bundle.get("feature_version") != GOAL_FEATURE_VERSION:
                    raise ValueError(
                        f"gbdt feature_version mismatch: {bundle.get('feature_version')} != {GOAL_FEATURE_VERSION}"
                    )
                self._goal_model = bundle["model"]
        else:
            self._feat_state = None

    def encode_with_ev(self, obs: Observation) -> tuple[np.ndarray, EVResult]:
        base = super().encode(obs)
        assert self.tracker is not None
        post = self.tracker.posterior()
        if self.goal_source == "gbdt":
            assert self._feat_state is not None and self._goal_model is not None
            changed = self._feat_state.update(obs)
            if self._cached_goal is None or changed or (obs.tick - self._last_pred_tick) >= self.refresh_ticks:
                rows = self._feat_state.rows(obs)
                raw = np.asarray(self._goal_model.predict_proba(rows)[:, 1], dtype=np.float64)
                raw = np.clip(raw, 1e-6, None)
                tot = float(raw.sum())
                self._cached_goal = (raw / tot).tolist() if tot > 0.0 else [0.25] * 4
                self._last_pred_tick = obs.tick
            post = _reweight_post(post, self.tracker.goal_probs(), self._cached_goal)
        ev = from_tracker(self.tracker, obs, post=post)
        extra = np.asarray(
            [v / 25.0 for v in ev.mv_buy]
            + [v / 25.0 for v in ev.mv_sell]
            + list(ev.goal)
            + [ev.hand_value / 100.0],
            dtype=np.float32,
        )
        return np.concatenate([base, extra]), ev

    def encode(self, obs: Observation) -> np.ndarray:
        return self.encode_with_ev(obs)[0]
