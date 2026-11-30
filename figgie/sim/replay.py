"""回放：从对局记录逐事件重建公开状态帧（格式同 Game.public_state，所有手牌可见）。"""
from __future__ import annotations

import copy
from itertools import groupby

from figgie.engine.game import RECENT_TRADES, GameRecord
from figgie.engine.types import SUIT_CODE, Side, Suit

from .storage import result_json


def replay_frames(record: GameRecord) -> list[dict]:
    cfg = record.cfg
    hands = copy.deepcopy(record.initial_hands)
    chips = [cfg.starting_chips - cfg.ante] * len(hands)
    bids: list[dict | None] = [None] * 4
    offers: list[dict | None] = [None] * 4
    last: list[int | None] = [None] * 4
    trades: list[dict] = []

    def frame(tick: int) -> dict:
        return {
            "tick": tick,
            "num_ticks": cfg.num_ticks,
            "tick_ms": cfg.tick_ms,
            "names": list(record.names),
            "chips": list(chips),
            "card_counts": [sum(h) for h in hands],
            "book": {SUIT_CODE[s]: {"bid": bids[s], "offer": offers[s], "last": last[s]} for s in Suit},
            "trades": list(reversed(trades[-RECENT_TRADES:])),
            "hands": [list(h) for h in hands],
            "viewer": None,
        }

    frames = [frame(0)]
    for tick, evs in groupby(record.events, key=lambda e: e.tick):
        for e in evs:
            if e.kind == "quote":
                book = bids if e.side == Side.BID else offers
                book[e.suit] = {"player": e.player, "price": e.price}
            elif e.kind == "cancel":
                (bids if e.side == Side.BID else offers)[e.suit] = None
            elif e.kind == "trade":
                hands[e.player][e.suit] += 1
                hands[e.other][e.suit] -= 1
                chips[e.player] -= e.price
                chips[e.other] += e.price
                last[e.suit] = e.price
                trades.append({"tick": e.tick, "suit": SUIT_CODE[e.suit], "price": e.price,
                               "buyer": e.player, "seller": e.other})
            elif e.kind == "clear":
                bids[:] = [None] * 4
                offers[:] = [None] * 4
        frames.append(frame(tick + 1))  # 与实时一致：处理完第 t 拍后时钟为 t+1
    if frames[-1]["tick"] < cfg.num_ticks:
        frames.append(frame(cfg.num_ticks))
    frames[-1]["result"] = result_json(record)
    return frames
