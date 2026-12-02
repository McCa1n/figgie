"""考虑多数奖金的结算期望与边际价值（EV）：买一张、卖一张对终局期望收益的边际影响。"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import comb

from figgie.engine.deck import all_deck_configs
from figgie.engine.observation import Observation
from figgie.engine.settle import GOAL_CARD_PAYOUT
from figgie.engine.types import Suit

from .belief import BeliefTracker, goal_probs

_CONFIGS = all_deck_configs()

# 按 (目标花色 g, 目标张数 n_g ∈ {8, 10}) 把 12 种牌堆分组，每组存对应的配置下标
_GROUPS: tuple[tuple[int, int, tuple[int, ...]], ...] = tuple(
    (int(g), ng, tuple(i for i, d in enumerate(_CONFIGS) if d.goal == g and d.counts[g] == ng))
    for g in Suit
    for ng in (8, 10)
)


@dataclass(frozen=True)
class EVResult:
    mv_buy: list[float]
    mv_sell: list[float]
    hand_value: float
    goal: list[float]


def _enum_share(
    c: int,
    pairs: tuple[tuple[int, int], ...],
    idx: int,
    rem: int,
    suffix_slots: tuple[int, ...],
    weight: int,
    max_y: int,
    ties: int,
    acc: list[float],
) -> None:
    """递归枚举对手未知目标牌分布 x_j（∑x_j = U），累加权重与平分奖金份额。"""
    if idx == len(pairs) - 1:
        k, s = pairs[idx]
        w = weight * comb(s, rem)
        y = k + rem
        if y > max_y:
            max_y, ties = y, 1
        elif y == max_y:
            ties += 1
        acc[0] += w
        if c > max_y:
            acc[1] += w
        elif c == max_y:
            acc[1] += w / (1 + ties)
        return

    k, s = pairs[idx]
    lo = max(0, rem - suffix_slots[idx + 1])
    hi = min(s, rem)
    for x in range(lo, hi + 1):
        y = k + x
        if y > max_y:
            n_max, n_ties = y, 1
        elif y == max_y:
            n_max, n_ties = max_y, ties + 1
        else:
            n_max, n_ties = max_y, ties
        _enum_share(c, pairs, idx + 1, rem - x, suffix_slots, weight * comb(s, x), n_max, n_ties, acc)


@lru_cache(maxsize=200_000)
def _share_cached(c: int, pairs: tuple[tuple[int, int], ...], u: int) -> float:
    """E[ 1{c >= max Y} / (1 + #{j: Y_j == c}) ]，pairs 为按 (known, slots) 排序后的元组。"""
    if not pairs:
        return 1.0
    if u == 0:
        max_y = max(k for k, _ in pairs)
        if c > max_y:
            return 1.0
        if c < max_y:
            return 0.0
        ties = sum(1 for k, _ in pairs if k == c)
        return 1.0 / (1 + ties)

    max_known = max(k for k, _ in pairs)
    if c < max_known:
        return 0.0
    max_possible = max(k + min(s, u) for k, s in pairs)
    if c > max_possible:
        return 1.0

    m = len(pairs)
    suf = [0] * m
    run = 0
    for j in range(m - 1, -1, -1):
        run += pairs[j][1]
        suf[j] = run
    acc = [0.0, 0.0]
    _enum_share(c, pairs, 0, u, tuple(suf), 1, -1, 0, acc)
    return acc[1] / acc[0] if acc[0] > 0 else 0.0


def _ev(c: int, known_g: tuple[int, ...], slots: tuple[int, ...], u: int, bonus: float) -> float:
    pairs = tuple(sorted(zip(known_g, slots)))
    return GOAL_CARD_PAYOUT * c + bonus * _share_cached(c, pairs, u)


def evaluate(
    post: Sequence[float],
    hand: Sequence[int],
    opp_known: Sequence[Sequence[int]],
    opp_slots: Sequence[int],
    pot: int = 200,
) -> EVResult:
    """在当前后验与对手持牌信息下，计算各花色边际买/卖价值与当前手牌估值。"""
    mv_buy = [0.0] * 4
    mv_sell = [0.0] * 4
    hand_value = 0.0
    slots = tuple(max(0, int(s)) for s in opp_slots)
    total_slots = sum(slots)
    n_opp = len(slots)

    for g, n_g, idxs in _GROUPS:
        prob = sum(float(post[i]) for i in idxs)
        if prob < 1e-6:
            continue
        c = int(hand[g])
        known_g = tuple(int(k[g]) for k in opp_known)
        u = max(0, min(n_g - c - sum(known_g), total_slots))
        bonus = float(pot - GOAL_CARD_PAYOUT * n_g)

        hold = _ev(c, known_g, slots, u, bonus)
        hand_value += prob * hold

        # 买一张：有未知目标牌时按空位比例扣减对应对手的未知牌和 U；否则扣减 known 最多者
        if u > 0:
            buy = 0.0
            for j, sj in enumerate(slots):
                if sj > 0:
                    n_slots = slots[:j] + (sj - 1,) + slots[j + 1:]
                    buy += (sj / total_slots) * _ev(c + 1, known_g, n_slots, u - 1, bonus)
        else:
            max_k = max(known_g) if known_g else 0
            if max_k > 0:
                j_top = known_g.index(max_k)
                n_known = known_g[:j_top] + (known_g[j_top] - 1,) + known_g[j_top + 1:]
            else:
                n_known = known_g
            buy = _ev(c + 1, n_known, slots, 0, bonus)
        mv_buy[g] += prob * (buy - hold)

        # 卖一张（手里至少有 1 张）：等可能卖给某个对手，对方 known+1
        if c >= 1 and n_opp > 0:
            sell = sum(
                _ev(c - 1, known_g[:j] + (known_g[j] + 1,) + known_g[j + 1:], slots, u, bonus)
                for j in range(n_opp)
            ) / n_opp
            mv_sell[g] += prob * (hold - sell)

    for s in range(4):
        if int(hand[s]) == 0:
            mv_sell[s] = mv_buy[s]

    return EVResult(mv_buy=mv_buy, mv_sell=mv_sell, hand_value=hand_value, goal=goal_probs(post))


def from_tracker(
    tracker: BeliefTracker,
    obs: Observation,
    post: Sequence[float] | None = None,
) -> EVResult:
    """从 BeliefTracker 和当前观测提取对手已知/未知牌，计算 EVResult。"""
    me = obs.seat
    n = len(obs.card_counts)
    order = [(me + k) % n for k in range(1, n)]
    opp_known = [tracker.known[p] for p in order]
    opp_slots = [max(0, obs.card_counts[p] - sum(tracker.known[p])) for p in order]
    p = tracker.posterior() if post is None else post
    return evaluate(p, obs.hand, opp_known, opp_slots, tracker.pot)
