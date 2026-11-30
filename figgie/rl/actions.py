"""离散动作空间（42 个）与动作掩码。掩码复用引擎的 validate，保证不被拒绝。

挂单价位相对于牌价值估计 v（与 bayes 同一套估值），让模型能像做市商一样围绕估值报价。"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from figgie.engine.market import validate
from figgie.engine.observation import Observation
from figgie.engine.types import Action, Bid, CancelAll, Offer, Suit

ACTION_SPACE = "value-relative-v1"  # 动作含义变了就改这个版本号，旧模型会被拒绝加载
PER_SUIT = 10
N_ACTIONS = 2 + 4 * PER_SUIT
BID_OFFSETS = (0, 2, 5)     # 挂买 floor(v) - offset
OFFER_OFFSETS = (1, 3, 6)   # 挂卖 ceil(v) + offset
DEFAULT_ASK = 30  # 无卖单时"卖价-1"的起点


def decode(index: int, obs: Observation, values: Sequence[float]) -> list[Action]:
    """0 不动；1 全撤；2+suit*10+k：k=0 吃卖单 1 砸买单 2 买价+1 3 卖价-1
    4-6 挂买 floor(v)-0/2/5，7-9 挂卖 ceil(v)+1/3/6。"""
    if index == 0:
        return []
    if index == 1:
        return [CancelAll()]
    s, k = divmod(index - 2, PER_SUIT)
    suit = Suit(s)
    bid, off = obs.bids[suit], obs.offers[suit]
    if k == 0:
        return [Bid(suit, off.price, ioc=True)] if off else []
    if k == 1:
        return [Offer(suit, bid.price, ioc=True)] if bid else []
    if k == 2:
        return [Bid(suit, bid.price + 1 if bid else 1)]
    if k == 3:
        return [Offer(suit, off.price - 1 if off else DEFAULT_ASK)]
    v = values[suit]
    if k <= 6:
        return [Bid(suit, math.floor(v) - BID_OFFSETS[k - 4])]
    return [Offer(suit, math.ceil(v) + OFFER_OFFSETS[k - 7])]


def action_mask(obs: Observation, values: Sequence[float]) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=bool)
    mask[0] = mask[1] = True
    me = obs.seat
    for i in range(2, N_ACTIONS):
        acts = decode(i, obs, values)
        mask[i] = bool(acts) and all(
            validate(me, a, obs.hand, obs.chips[me], obs.bids, obs.offers) is None for a in acts
        )
    return mask
