"""v2 升级表格特征：跨花色联合信息 + 对手级共识特征（54 维）及价值回归附加特征（共 62 维）。"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from figgie.agents.belief import BeliefTracker, goal_probs, posterior
from figgie.agents.ev import EVResult
from figgie.engine.observation import Observation
from figgie.engine.types import Suit, same_color

from .features import FEATURE_NAMES as FEATURE_NAMES_V1

FEATURE_VERSION_V2 = "goal-v2"
VAL_FEATURE_VERSION = "val-v1"

_CROSS_NAMES: tuple[str, ...] = (
    "hand_o_hi", "hand_o_lo",
    "static_goal_o_hi", "static_goal_o_lo",
    "tracker_goal_o_hi", "tracker_goal_o_lo",
    "flow_o_hi", "flow_o_lo", "flow_margin_s",
    "opp_bid_max_o_hi", "opp_bid_max_o_lo", "opp_bid_margin_s",
    "opp_off_min_o_hi", "opp_off_min_o_lo",
)

_CONSENSUS_NAMES: tuple[str, ...] = (
    "n_opps_bid_ge10_s", "n_opps_bid_ge15_s", "n_opps_bid_ge10_q",
    "n_opps_off_le14_s", "n_opps_off_le14_q",
    "opp_bid_2nd_s",
    "opp_net_max_s", "opp_net_sum_s", "opp_net_sum_q",
    "n_opps_net_pos_s",
    "total_trades",
)

FEATURE_NAMES_V2: tuple[str, ...] = FEATURE_NAMES_V1 + _CROSS_NAMES + _CONSENSUS_NAMES

_VAL_EXTRA_NAMES: tuple[str, ...] = (
    "ev_mv_buy_s", "ev_mv_sell_s", "ev_goal_s", "ev_hand_value",
    "my_minus_opp_known_max_s",
    "book_off_minus_ev_buy", "book_bid_minus_ev_sell",
    "my_chips_ratio",
)

VAL_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES_V2 + _VAL_EXTRA_NAMES

_MISSING_OFFER = 40.0


class GoalFeatureStateV2:
    """单个席位的 v2 特征状态：跟踪 BeliefTracker、成交统计、对手净买入。"""

    def __init__(self, seat: int, initial_hand: Sequence[int], num_players: int, pot: int = 200) -> None:
        self.seat = seat
        self.initial = tuple(int(x) for x in initial_hand)
        self.n = num_players
        self.tracker = BeliefTracker(seat, self.initial, num_players, pot)
        self.static_goal = goal_probs(posterior(self.initial))
        self.trade_count = [0] * 4
        self.trade_sum = [0.0] * 4
        self.last_price = [0.0] * 4
        self.opp_net = [[0] * 4 for _ in range(num_players)]
        self.total_trades = 0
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
                self.total_trades += 1
                if 0 <= e.player < self.n:
                    self.opp_net[e.player][s] += 1
                if 0 <= e.other < self.n:
                    self.opp_net[e.other][s] -= 1
        self._seen = len(events)
        return self.tracker.update(events)

    def rows(self, obs: Observation) -> np.ndarray:
        """返回形状为 (4, 54) 的 float32 特征矩阵，第 s 行对应花色 s。"""
        t_frac = obs.tick / max(1, obs.num_ticks)
        tr = self.tracker
        t_goal = tr.goal_probs()
        flow = tr.flow_scores()
        rev = tr.revealed
        opps = [p for p in range(self.n) if p != self.seat]

        opp_bid_max_all = [max((tr.best_bid[p][u] for p in opps), default=0) for u in range(4)]
        opp_off_min_all = [
            min((tr.best_offer[p][u] for p in opps if tr.best_offer[p][u] is not None), default=_MISSING_OFFER)
            for u in range(4)
        ]

        out = np.zeros((4, len(FEATURE_NAMES_V2)), dtype=np.float32)
        for s in Suit:
            si = int(s)
            qi = int(same_color(s))
            others = [u for u in range(4) if u not in (si, qi)]
            others.sort(key=lambda u: (-self.initial[u], u))
            o_hi, o_lo = others[0], others[1]

            bids_s = sorted((tr.best_bid[p][si] for p in opps), reverse=True)
            bids_q = [tr.best_bid[p][qi] for p in opps]
            offs_s = [tr.best_offer[p][si] for p in opps if tr.best_offer[p][si] is not None]
            offs_q = [tr.best_offer[p][qi] for p in opps if tr.best_offer[p][qi] is not None]
            known_s = [tr.known[p][si] for p in opps]
            net_s = [self.opp_net[p][si] for p in opps]
            net_q = [self.opp_net[p][qi] for p in opps]

            cnt_s, cnt_q = self.trade_count[si], self.trade_count[qi]
            mean_s = self.trade_sum[si] / cnt_s if cnt_s else 0.0
            mean_q = self.trade_sum[qi] / cnt_q if cnt_q else 0.0
            b_s = obs.bids[si]
            o_s = obs.offers[si]

            max_other_flow = max(flow[u] for u in range(4) if u != si)
            max_other_bid = max(opp_bid_max_all[u] for u in range(4) if u != si)

            out[si] = (
                # v1 的 29 维
                t_frac,
                float(self.initial[si]), float(self.initial[qi]),
                float(self.initial[o_hi]), float(self.initial[o_lo]),
                float(obs.hand[si]), float(obs.hand[qi]),
                float(self.static_goal[si]),
                float(t_goal[si]), float(t_goal[qi]),
                float(flow[si]), float(flow[qi]),
                float(rev[si]), float(rev[qi]), float(rev[o_hi] + rev[o_lo]),
                float(bids_s[0] if bids_s else 0), float(sum(bids_s)), float(max(bids_q, default=0)),
                float(min(offs_s)) if offs_s else _MISSING_OFFER,
                float(min(offs_q)) if offs_q else _MISSING_OFFER,
                float(sum(known_s)), float(max(known_s, default=0)),
                float(cnt_s), mean_s, float(cnt_q), mean_q, self.last_price[si],
                float(b_s.price) if b_s is not None else 0.0,
                float(o_s.price) if o_s is not None else _MISSING_OFFER,
                # 跨花色联合 14 维
                float(obs.hand[o_hi]), float(obs.hand[o_lo]),
                float(self.static_goal[o_hi]), float(self.static_goal[o_lo]),
                float(t_goal[o_hi]), float(t_goal[o_lo]),
                float(flow[o_hi]), float(flow[o_lo]), float(flow[si] - max_other_flow),
                float(opp_bid_max_all[o_hi]), float(opp_bid_max_all[o_lo]),
                float(opp_bid_max_all[si] - max_other_bid),
                float(opp_off_min_all[o_hi]), float(opp_off_min_all[o_lo]),
                # 对手级共识与竞价烈度 11 维
                float(sum(1 for b in bids_s if b >= 10)),
                float(sum(1 for b in bids_s if b >= 15)),
                float(sum(1 for b in bids_q if b >= 10)),
                float(sum(1 for o in offs_s if o <= 14)),
                float(sum(1 for o in offs_q if o <= 14)),
                float(bids_s[1] if len(bids_s) >= 2 else 0),
                float(max(net_s, default=0)),
                float(sum(net_s)),
                float(sum(net_q)),
                float(sum(1 for x in net_s if x > 0)),
                float(self.total_trades),
            )
        return out


_IDX_KNOWN_MAX = FEATURE_NAMES_V2.index("opp_known_max_s")


def build_val_rows(goal_rows: np.ndarray, ev: EVResult, obs: Observation, start_chips: float = 350.0) -> np.ndarray:
    """在 54 维 goal-v2 特征基础上追加 8 维 EV 与盘口差价特征，得到 (4, 62) 矩阵。"""
    extra = np.zeros((4, len(_VAL_EXTRA_NAMES)), dtype=np.float32)
    chips_ratio = float(obs.chips[obs.seat]) / start_chips
    for s in range(4):
        mv_b = float(ev.mv_buy[s])
        mv_s = float(ev.mv_sell[s])
        off = obs.offers[s]
        bid = obs.bids[s]
        off_diff = float(off.price) - mv_b if off is not None else 20.0
        bid_diff = float(bid.price) - mv_s if bid is not None else -20.0
        extra[s] = (
            mv_b,
            mv_s,
            float(ev.goal[s]),
            float(ev.hand_value),
            float(obs.hand[s]) - float(goal_rows[s, _IDX_KNOWN_MAX]),
            off_diff,
            bid_diff,
            chips_ratio,
        )
    return np.concatenate([goal_rows, extra], axis=1)
