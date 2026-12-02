"""gbdt_v2（方案一 + 二）：3 类校准 GBDT 读盘 + 竞争感知与反竞价战交易层。"""
from __future__ import annotations

import math
from pathlib import Path

from figgie.engine.deck import all_deck_configs
from figgie.engine.observation import Observation
from figgie.engine.types import Action, Cancel, Side, Suit
from figgie.ml.features_v2 import FEATURE_VERSION_V2, GoalFeatureStateV2
from figgie.ml.paths import load_goal_v2_model
from figgie.ml.train_goal_v2 import predict_8groups

from .base import GameStartInfo
from .ev import from_tracker
from .ev_bot import EVAgent

_CONFIGS = all_deck_configs()
# 8 组 (g, 8/10) -> 对应的 12 种牌堆下标
_GROUP_DECKS: tuple[tuple[int, ...], ...] = tuple(
    tuple(i for i, d in enumerate(_CONFIGS) if int(d.goal) == g and d.counts[d.goal] == ng)
    for g in range(4)
    for ng in (8, 10)
)


def _probs8_to_post12(probs8: list[float], tracker_post: list[float]) -> list[float]:
    """将 8 组 (g, 8/10) 概率精确映射回 12 种牌堆后验，组内按 tracker_post 比例分配。"""
    out = [0.0] * len(_CONFIGS)
    for p_grp, idxs in zip(probs8, _GROUP_DECKS):
        if len(idxs) == 1:
            out[idxs[0]] = float(p_grp)
        else:
            w = [max(0.0, float(tracker_post[i])) for i in idxs]
            sw = sum(w)
            for idx, wi in zip(idxs, w):
                out[idx] = float(p_grp) * (wi / sw if sw > 0.0 else 1.0 / len(idxs))
    tot = sum(out)
    return [x / tot for x in out] if tot > 0.0 else tracker_post


class GBDTv2Agent(EVAgent):
    name = "gbdt_v2"

    def __init__(
        self,
        seed: int | None = None,
        model_path: str | None = None,
        edge: float = 2.0,
        take_edge: float = 1.5,
        refresh_ticks: int = 8,
    ) -> None:
        super().__init__(seed, edge=edge, take_edge=take_edge)
        bundle = load_goal_v2_model(Path(model_path) if model_path else None)
        if bundle.get("feature_version") != FEATURE_VERSION_V2:
            raise ValueError(
                f"gbdt_v2 feature_version mismatch: {bundle.get('feature_version')} != {FEATURE_VERSION_V2}"
            )
        self._model = bundle["model"]
        self._temp = float(bundle.get("temp", 1.0))
        self.refresh_ticks = refresh_ticks
        self._feat_state: GoalFeatureStateV2 | None = None
        self._cached_probs8: list[float] | None = None
        self._last_pred_tick: int = -refresh_ticks

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        self._feat_state = GoalFeatureStateV2(info.seat, info.hand, info.num_players, info.cfg.pot)
        self._cached_probs8 = None
        self._last_pred_tick = -self.refresh_ticks

    def _update_probs8(self, obs: Observation) -> list[float]:
        assert self._feat_state is not None
        changed = self._feat_state.update(obs)
        if self._cached_probs8 is None or changed or (obs.tick - self._last_pred_tick) >= self.refresh_ticks:
            x = self._feat_state.rows(obs)
            probs8, _ = predict_8groups(self._model, x, temp=self._temp)
            self._cached_probs8 = probs8[0].tolist()
            self._last_pred_tick = obs.tick
        return self._cached_probs8

    def _adjusted_values(self, obs: Observation, changed: bool) -> tuple[list[float], list[float]]:
        assert self.tracker is not None
        probs8 = self._update_probs8(obs)
        ov_key = tuple(round(x, 6) for x in probs8)
        key = (obs.hand, obs.card_counts, ov_key)
        if changed or self._ev is None or key != self._ev_key:
            post_v2 = _probs8_to_post12(probs8, self.tracker.posterior())
            self._ev = from_tracker(self.tracker, obs, post=post_v2)
            self._ev_key = key

        ev = self._ev
        assert ev is not None
        me = obs.seat
        opps = [p for p in range(self.tracker.n) if p != me]
        t_frac = obs.tick / max(1, obs.num_ticks)

        adj_buy: list[float] = []
        adj_sell: list[float] = []
        for s in Suit:
            si = int(s)
            base = 10.0 * ev.goal[si]
            b_buy = max(0.0, ev.mv_buy[si] - base)
            b_sell = max(0.0, ev.mv_sell[si] - base)

            n_chasing = sum(
                1 for p in opps if self.tracker.best_bid[p][si] >= 12 or self.tracker.known[p][si] >= 2
            )
            max_opp_k = max((self.tracker.known[p][si] for p in opps), default=0)

            buy_val = base + b_buy * (0.45 + 0.55 * t_frac) / (1.0 + 0.45 * n_chasing)
            if n_chasing >= 1 and obs.hand[si] <= max_opp_k:
                sell_factor = 1.0 / (1.0 + 0.50 * n_chasing)
            else:
                sell_factor = 0.85 + 0.15 * t_frac
            sell_val = base + b_sell * sell_factor

            adj_buy.append(buy_val)
            adj_sell.append(sell_val)
        return adj_buy, adj_sell

    def act(self, obs: Observation) -> list[Action]:
        assert self.tracker is not None
        changed = self.tracker.update(obs.events)
        if changed:
            self.post = self.tracker.posterior()
            self.values = self.tracker.card_values()
        adj_buy, adj_sell = self._adjusted_values(obs, changed)

        acts: list[Action] = []
        take = self.take_action(obs, self.take_edge, buy_values=adj_buy, sell_values=adj_sell)
        if take is not None:
            acts.append(take)

        me = obs.seat
        for s in Suit:
            bid, off = obs.bids[s], obs.offers[s]
            if bid is not None and bid.player == me and bid.price > math.floor(adj_buy[s]) + 1:
                acts.append(Cancel(s, Side.BID))
            if off is not None and off.player == me and off.price < math.ceil(adj_sell[s]) - 1:
                acts.append(Cancel(s, Side.OFFER))

        return acts + self.quote_actions(obs, self.edge, buy_values=adj_buy, sell_values=adj_sell)
