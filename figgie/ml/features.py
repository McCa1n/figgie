"""目标花色预测的表格特征：训练与推理共用同一份特征构造逻辑。"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from figgie.agents.belief import BeliefTracker, goal_probs, posterior
from figgie.engine.observation import Observation
from figgie.engine.types import Suit, same_color

FEATURE_VERSION = "goal-v1"
FEATURE_NAMES: tuple[str, ...] = (
    "t",
    "init_s", "init_q", "init_o_hi", "init_o_lo",
    "hand_s", "hand_q",
    "static_goal_s",
    "tracker_goal_s", "tracker_goal_q",
    "flow_s", "flow_q",
    "rev_s", "rev_q", "rev_other",
    "opp_bid_max_s", "opp_bid_sum_s", "opp_bid_max_q",
    "opp_off_min_s", "opp_off_min_q",
    "opp_known_sum_s", "opp_known_max_s",
    "trade_cnt_s", "trade_mean_s", "trade_cnt_q", "trade_mean_q", "last_price_s",
    "book_bid_s", "book_off_s",
)

_MISSING_OFFER = 40.0


class GoalFeatureState:
    """单个席位的特征状态：封装 BeliefTracker 与成交统计，每拍或隔拍增量更新。"""

    def __init__(self, seat: int, initial_hand: Sequence[int], num_players: int, pot: int = 200) -> None:
        self.seat = seat
        self.initial = tuple(int(x) for x in initial_hand)
        self.n = num_players
        self.tracker = BeliefTracker(seat, self.initial, num_players, pot)
        self.static_goal = goal_probs(posterior(self.initial))
        self.trade_count = [0] * 4
        self.trade_sum = [0.0] * 4
        self.last_price = [0.0] * 4
        self._seen = 0

    def update(self, obs: Observation) -> bool:
        """增量处理自上次调用以来的新事件；若 BeliefTracker 后验有变化则返回 True。"""
        events = obs.events
        for e in events[self._seen:]:
            if e.kind == "trade" and e.suit is not None:
                s = int(e.suit)
                self.trade_count[s] += 1
                self.trade_sum[s] += float(e.price)
                self.last_price[s] = float(e.price)
        self._seen = len(events)
        return self.tracker.update(events)

    def rows(self, obs: Observation) -> np.ndarray:
        """返回形状为 (4, F) 的 float32 特征矩阵，第 s 行对应花色 s。"""
        t_frac = obs.tick / max(1, obs.num_ticks)
        tr = self.tracker
        t_goal = tr.goal_probs()
        flow = tr.flow_scores()
        rev = tr.revealed
        opps = [p for p in range(self.n) if p != self.seat]

        out = np.zeros((4, len(FEATURE_NAMES)), dtype=np.float32)
        for s in Suit:
            si = int(s)
            qi = int(same_color(s))
            others = [u for u in range(4) if u not in (si, qi)]
            others.sort(key=lambda u: (-self.initial[u], u))
            o_hi, o_lo = others[0], others[1]

            bids_s = [tr.best_bid[p][si] for p in opps]
            bids_q = [tr.best_bid[p][qi] for p in opps]
            offs_s = [tr.best_offer[p][si] for p in opps if tr.best_offer[p][si] is not None]
            offs_q = [tr.best_offer[p][qi] for p in opps if tr.best_offer[p][qi] is not None]
            known_s = [tr.known[p][si] for p in opps]

            cnt_s, cnt_q = self.trade_count[si], self.trade_count[qi]
            mean_s = self.trade_sum[si] / cnt_s if cnt_s else 0.0
            mean_q = self.trade_sum[qi] / cnt_q if cnt_q else 0.0
            b_s = obs.bids[si]
            o_s = obs.offers[si]

            out[si] = (
                t_frac,
                float(self.initial[si]), float(self.initial[qi]),
                float(self.initial[o_hi]), float(self.initial[o_lo]),
                float(obs.hand[si]), float(obs.hand[qi]),
                float(self.static_goal[si]),
                float(t_goal[si]), float(t_goal[qi]),
                float(flow[si]), float(flow[qi]),
                float(rev[si]), float(rev[qi]), float(rev[o_hi] + rev[o_lo]),
                float(max(bids_s, default=0)), float(sum(bids_s)), float(max(bids_q, default=0)),
                float(min(offs_s)) if offs_s else _MISSING_OFFER,
                float(min(offs_q)) if offs_q else _MISSING_OFFER,
                float(sum(known_s)), float(max(known_s, default=0)),
                float(cnt_s), mean_s, float(cnt_q), mean_q, self.last_price[si],
                float(b_s.price) if b_s is not None else 0.0,
                float(o_s.price) if o_s is not None else _MISSING_OFFER,
            )
        return out
