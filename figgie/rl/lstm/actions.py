"""分花色动作空间：每次决策给 4 个花色各选一个子动作（14 选 1），最多 8 个引擎动作。

子动作：0 不动；1 吃卖单；2 砸买单；3 买价+1；4 卖价-1；5-7 挂买 floor(v)-0/2/5；
8-10 挂卖 ceil(v)+1/3/6；11 撤我的买单；12 撤我的卖单；13 双边报价 floor(v)-2 / ceil(v)+2。
v 是 BeliefTracker 的实时牌价值。掩码复用引擎的 validate，保证单个子动作不会被拒。
"""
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


def suit_actions(s: Suit, k: int, obs: Observation, values: Sequence[float]) -> list[Action]:
    me = obs.seat
    bid, off = obs.bids[s], obs.offers[s]
    v = values[s]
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
        return [Bid(s, math.floor(v) - (0, 2, 5)[k - 5])]
    if 8 <= k <= 10:
        return [Offer(s, math.ceil(v) + (1, 3, 6)[k - 8])]
    if k == 11:
        return [Cancel(s, Side.BID)] if bid and bid.player == me else []
    if k == 12:
        return [Cancel(s, Side.OFFER)] if off and off.player == me else []
    if k == 13:
        return [Bid(s, math.floor(v) - 2), Offer(s, math.ceil(v) + 2)]
    raise ValueError(k)


def decode(subs: Sequence[int], obs: Observation, values: Sequence[float]) -> list[Action]:
    """吃单放最前（一成交就会清空盘口），总数不超过每拍上限。"""
    takes, rest = [], []
    for s in Suit:
        acts = suit_actions(s, int(subs[s]), obs, values)
        (takes if subs[s] in TAKES else rest).extend(acts)
    return (takes + rest)[:MAX_ACTIONS]


def action_mask(obs: Observation, values: Sequence[float]) -> np.ndarray:
    me = obs.seat
    mask = np.zeros((4, N_SUB), dtype=bool)
    mask[:, 0] = True
    for s in Suit:
        for k in range(1, N_SUB):
            acts = suit_actions(s, k, obs, values)
            mask[s, k] = bool(acts) and all(
                validate(me, a, obs.hand, obs.chips[me], obs.bids, obs.offers) is None for a in acts)
    return mask
