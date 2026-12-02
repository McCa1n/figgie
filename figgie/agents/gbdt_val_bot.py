"""gbdt_val（方案三）：两阶段纯 GBDT，用回归模型直接预测买入/卖出 1 张牌的事后边际收益。"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from figgie.agents.ev import EVResult, from_tracker
from figgie.agents.ev_bot import EVAgent, _reweight_post
from figgie.engine.observation import Observation
from figgie.engine.types import Action, Cancel, Side, Suit
from figgie.ml.features import FEATURE_VERSION as GOAL_V1_VERSION
from figgie.ml.features import GoalFeatureState
from figgie.ml.features_v2 import VAL_FEATURE_VERSION, GoalFeatureStateV2, build_val_rows
from figgie.ml.paths import goal_model_path, load_goal_model, load_val_model

from .base import GameStartInfo


class GBDTValAgent(EVAgent):
    name = "gbdt_val"

    def __init__(
        self,
        seed: int | None = None,
        val_model_path: str | None = None,
        goal_model_path_arg: str | None = None,
        edge: float = 2.0,
        take_edge: float = 1.5,
        refresh_ticks: int = 8,
    ) -> None:
        super().__init__(seed, edge=edge, take_edge=take_edge)
        val_bundle = load_val_model(Path(val_model_path) if val_model_path else None)
        if val_bundle.get("feature_version") != VAL_FEATURE_VERSION:
            raise ValueError(
                f"val_gbdt feature_version mismatch: {val_bundle.get('feature_version')} != {VAL_FEATURE_VERSION}"
            )
        self._reg_buy = val_bundle["model_buy"]
        self._reg_sell = val_bundle["model_sell"]

        gp = Path(goal_model_path_arg) if goal_model_path_arg else goal_model_path()
        self._goal_clf = None
        if gp.exists():
            gb = load_goal_model(gp)
            if gb.get("feature_version") != GOAL_V1_VERSION:
                raise ValueError(f"goal_gbdt feature_version mismatch: {gb.get('feature_version')}")
            self._goal_clf = gb["model"]

        self.refresh_ticks = refresh_ticks
        self._st2: GoalFeatureStateV2 | None = None
        self._st1: GoalFeatureState | None = None
        self._start_chips = 350.0
        self._cached_mv: tuple[list[float], list[float], list[float]] | None = None
        self._last_key: tuple | None = None
        self._last_pred_tick: int = -refresh_ticks

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        self._st2 = GoalFeatureStateV2(info.seat, info.hand, info.num_players, info.cfg.pot)
        self._st1 = GoalFeatureState(info.seat, info.hand, info.num_players, info.cfg.pot) if self._goal_clf else None
        self._start_chips = float(info.cfg.starting_chips)
        self._cached_mv = None
        self._last_key = None
        self._last_pred_tick = -self.refresh_ticks

    def belief(self) -> list[float] | None:
        if self._cached_mv is not None:
            return list(self._cached_mv[2])
        return super().belief()

    def _predict_mv(self, obs: Observation, changed: bool) -> tuple[list[float], list[float]]:
        assert self.tracker is not None and self._st2 is not None
        st2_changed = self._st2.update(obs)
        if self._st1 is not None:
            self._st1.update(obs)
        key = (obs.hand, obs.card_counts, obs.chips[obs.seat])
        need_pred = (
            self._cached_mv is None
            or changed
            or st2_changed
            or key != self._last_key
            or (obs.tick - self._last_pred_tick) >= self.refresh_ticks
        )
        if need_pred:
            post = self.tracker.posterior()
            if self._goal_clf is not None and self._st1 is not None:
                raw = np.asarray(self._goal_clf.predict_proba(self._st1.rows(obs))[:, 1], dtype=np.float64)
                raw = np.clip(raw, 1e-6, None)
                tot = float(raw.sum())
                ov = (raw / tot).tolist() if tot > 0.0 else [0.25] * 4
                post = _reweight_post(post, self.tracker.goal_probs(), ov)
            ev: EVResult = from_tracker(self.tracker, obs, post=post)
            gr = self._st2.rows(obs)
            vr = build_val_rows(gr, ev, obs, self._start_chips)
            mv_buy = np.clip(self._reg_buy.predict(vr), 0.0, 100.0).tolist()
            mv_sell = np.clip(self._reg_sell.predict(vr), 0.0, 100.0).tolist()
            self._cached_mv = (mv_buy, mv_sell, ev.goal)
            self._last_key = key
            self._last_pred_tick = obs.tick
        assert self._cached_mv is not None
        return self._cached_mv[0], self._cached_mv[1]

    def act(self, obs: Observation) -> list[Action]:
        assert self.tracker is not None
        changed = self.tracker.update(obs.events)
        if changed:
            self.post = self.tracker.posterior()
            self.values = self.tracker.card_values()
        mv_buy, mv_sell = self._predict_mv(obs, changed)

        acts: list[Action] = []
        take = self.take_action(obs, self.take_edge, buy_values=mv_buy, sell_values=mv_sell)
        if take is not None:
            acts.append(take)

        me = obs.seat
        for s in Suit:
            bid, off = obs.bids[s], obs.offers[s]
            if bid is not None and bid.player == me and bid.price > math.floor(mv_buy[s]) + 1:
                acts.append(Cancel(s, Side.BID))
            if off is not None and off.player == me and off.price < math.ceil(mv_sell[s]) - 1:
                acts.append(Cancel(s, Side.OFFER))

        return acts + self.quote_actions(obs, self.edge, buy_values=mv_buy, sell_values=mv_sell)
