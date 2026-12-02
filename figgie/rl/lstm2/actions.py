"""LSTM v2 分花色动作空间：买单锚定 mv_buy，卖单锚定 mv_sell。"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from figgie.engine.market import validate
from figgie.engine.observation import Observation
from figgie.engine.types import Action, Bid, Cancel, Offer, Side, Suit

N_SUB = 14
TAKES = (1, 2)
DEFAULT_ASK = 30
MAX_ACTIONS = 8


def suit_actions(
    s: Suit,
    k: int,
    obs: Observation,
    mv_buy: Sequence[float],
    mv_sell: Sequence[float],
) -> list[Action]:
    me = obs.seat
    bid, off = obs.bids[s], obs.offers[s]
    vb, vs = mv_buy[s], mv_sell[s]
    if k == 0:
        return []
    if k == 1:
        return [Bid(s, off.price, ioc=True)] if off else []
    if k == 2:
        return [Offer(s, bid.price, ioc=True)] if bid else []
    if k == 3:
        return [Bid(s, bid.price + 1 if bid else 1)]
    if k == 4:
        return [Offer(s, off.price - 1 if off else DEFAULT_ASK)]
    if 5 <= k <= 7:
        return [Bid(s, math.floor(vb) - (0, 2, 5)[k - 5])]
    if 8 <= k <= 10:
        return [Offer(s, math.ceil(vs) + (1, 3, 6)[k - 8])]
    if k == 11:
        return [Cancel(s, Side.BID)] if bid and bid.player == me else []
    if k == 12:
        return [Cancel(s, Side.OFFER)] if off and off.player == me else []
    if k == 13:
        b = math.floor(vb) - 2
        a = math.ceil(vs) + 2
        if b >= a:
            return []
        return [Bid(s, b), Offer(s, a)]
    raise ValueError(k)


def decode(
    subs: Sequence[int],
    obs: Observation,
    mv_buy: Sequence[float],
    mv_sell: Sequence[float],
) -> list[Action]:
    """吃单放最前，总数不超过每拍上限。"""
    takes, rest = [], []
    for s in Suit:
        acts = suit_actions(s, int(subs[s]), obs, mv_buy, mv_sell)
        (takes if subs[s] in TAKES else rest).extend(acts)
    return (takes + rest)[:MAX_ACTIONS]


def action_mask(
    obs: Observation,
    mv_buy: Sequence[float],
    mv_sell: Sequence[float],
) -> np.ndarray:
    me = obs.seat
    mask = np.zeros((4, N_SUB), dtype=bool)
    mask[:, 0] = True
    for s in Suit:
        for k in range(1, N_SUB):
            acts = suit_actions(s, k, obs, mv_buy, mv_sell)
            mask[s, k] = bool(acts) and all(
                validate(me, a, obs.hand, obs.chips[me], obs.bids, obs.offers) is None for a in acts
            )
    return mask
