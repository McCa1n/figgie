"""gbdt：用 GBDT 读盘模型预测目标花色概率，再代入 EV 边际价值模型交易。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from figgie.engine.observation import Observation
from figgie.ml.features import FEATURE_VERSION, GoalFeatureState
from figgie.ml.paths import load_goal_model

from .base import GameStartInfo
from .ev_bot import EVAgent


class GBDTAgent(EVAgent):
    name = "gbdt"

    def __init__(self, seed: int | None = None, model_path: str | None = None,
                 edge: float = 2.0, take_edge: float = 1.0, refresh_ticks: int = 8) -> None:
        super().__init__(seed, edge=edge, take_edge=take_edge)
        bundle = load_goal_model(Path(model_path) if model_path else None)
        if bundle.get("feature_version") != FEATURE_VERSION:
            raise ValueError(
                f"gbdt model feature_version mismatch: {bundle.get('feature_version')} != {FEATURE_VERSION}"
            )
        self._model = bundle["model"]
        self.refresh_ticks = refresh_ticks
        self._feat_state: GoalFeatureState | None = None
        self._cached_goal: list[float] | None = None
        self._last_pred_tick: int = -refresh_ticks

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        self._feat_state = GoalFeatureState(info.seat, info.hand, info.num_players, info.cfg.pot)
        self._cached_goal = None
        self._last_pred_tick = -self.refresh_ticks

    def goal_override(self, obs: Observation) -> list[float] | None:
        assert self._feat_state is not None
        changed = self._feat_state.update(obs)
        if self._cached_goal is None or changed or (obs.tick - self._last_pred_tick) >= self.refresh_ticks:
            x = self._feat_state.rows(obs)
            raw = np.asarray(self._model.predict_proba(x)[:, 1], dtype=np.float64)
            raw = np.clip(raw, 1e-6, None)
            total = float(raw.sum())
            self._cached_goal = (raw / total).tolist() if total > 0.0 else [0.25] * 4
            self._last_pred_tick = obs.tick
        return self._cached_goal
