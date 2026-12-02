"""ev_bot：基于多数奖金边际价值（EVResult）交易，并及时撤掉过时挂单。"""
from __future__ import annotations

import math

from figgie.engine.deck import all_deck_configs
from figgie.engine.observation import Observation
from figgie.engine.types import Action, Cancel, Side, Suit

from .base import GameStartInfo
from .ev import EVResult, evaluate, from_tracker
from .registry import register
from .value_base import ValueAgent

_CONFIGS = all_deck_configs()


def _reweight_post(post: list[float], tracker_goal: list[float], override: list[float]) -> list[float]:
    """用外部目标花色概率覆盖重新加权 12 种牌堆后验。"""
    w = [
        p * float(override[d.goal]) / max(float(tracker_goal[d.goal]), 1e-9)
        for p, d in zip(post, _CONFIGS)
    ]
    total = sum(w)
    if total <= 0.0:
        return post
    return [x / total for x in w]


@register("ev_bot")
class EVAgent(ValueAgent):
    name = "ev_bot"

    def __init__(self, seed: int | None = None, edge: float = 2.0, take_edge: float = 1.0) -> None:
        super().__init__(seed, dynamic=True)
        self.edge = edge
        self.take_edge = take_edge
        self._ev: EVResult | None = None
        self._ev_key: tuple | None = None

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        opp_known = [[0] * 4 for _ in range(info.num_players - 1)]
        opp_slots = [info.cfg.hand_size] * (info.num_players - 1)
        self._ev = evaluate(self.post, info.hand, opp_known, opp_slots, info.cfg.pot)
        self._ev_key = None

    def goal_override(self, obs: Observation) -> list[float] | None:
        """子类（如 gbdt）可覆盖此钩子提供替代的目标花色概率分布。"""
        return None

    def _update_ev(self, obs: Observation, tracker_changed: bool) -> EVResult:
        assert self.tracker is not None
        override = self.goal_override(obs)
        ov_key = tuple(round(float(x), 6) for x in override) if override is not None else None
        key = (obs.hand, obs.card_counts, ov_key)
        if tracker_changed or self._ev is None or key != self._ev_key:
            post = self.post
            if override is not None:
                post = _reweight_post(post, self.tracker.goal_probs(), override)
            self._ev = from_tracker(self.tracker, obs, post=post)
            self._ev_key = key
        return self._ev

    def belief(self) -> list[float] | None:
        if self._ev is not None:
            return list(self._ev.goal)
        return super().belief()

    def act(self, obs: Observation) -> list[Action]:
        assert self.tracker is not None
        changed = self.tracker.update(obs.events)
        if changed:
            self.post = self.tracker.posterior()
            self.values = self.tracker.card_values()
        ev = self._update_ev(obs, changed)

        acts: list[Action] = []
        take = self.take_action(obs, self.take_edge, buy_values=ev.mv_buy, sell_values=ev.mv_sell)
        if take is not None:
            acts.append(take)

        # 撤掉已经过时的挂单（买价明显高于当前边际买价，或卖价明显低于当前边际卖价）
        me = obs.seat
        for s in Suit:
            bid, off = obs.bids[s], obs.offers[s]
            if bid is not None and bid.player == me and bid.price > math.floor(ev.mv_buy[s]) + 1:
                acts.append(Cancel(s, Side.BID))
            if off is not None and off.player == me and off.price < math.ceil(ev.mv_sell[s]) - 1:
                acts.append(Cancel(s, Side.OFFER))

        return acts + self.quote_actions(obs, self.edge, buy_values=ev.mv_buy, sell_values=ev.mv_sell)
