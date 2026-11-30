"""贝叶斯信念：根据手牌在 12 种牌堆构成上做精确推断。"""
from __future__ import annotations

from collections.abc import Sequence
from math import comb

from figgie.engine.deck import all_deck_configs
from figgie.engine.types import Suit

_CONFIGS = all_deck_configs()


def posterior(hand: Sequence[int]) -> list[float]:
    """P(构成 | 手牌)，顺序同 all_deck_configs()。
    似然 ∝ ∏ C(n_s, h_s)（多元超几何，公共分母约掉），均匀先验。"""
    weights = []
    for d in _CONFIGS:
        w = 1
        for s in Suit:
            if hand[s] > d.counts[s]:
                w = 0
                break
            w *= comb(d.counts[s], hand[s])
        weights.append(w)
    total = sum(weights)
    if total == 0:
        return [1 / len(_CONFIGS)] * len(_CONFIGS)
    return [w / total for w in weights]


def goal_probs(post: Sequence[float]) -> list[float]:
    """按 Suit 索引的 P(该花色是目标)。"""
    out = [0.0] * 4
    for p, d in zip(post, _CONFIGS):
        out[d.goal] += p
    return out


def card_values(post: Sequence[float], pot: int = 200) -> list[float]:
    """每花色一张牌的期望价值（固定单价）：目标牌值 pot/目标张数（8 张→25，10 张→20）。"""
    out = [0.0] * 4
    for p, d in zip(post, _CONFIGS):
        out[d.goal] += p * pot / d.counts[d.goal]
    return out
