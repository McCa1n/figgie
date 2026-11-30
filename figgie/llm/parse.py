"""把模型输出解析成引擎动作。非法项丢弃并标记 ok=False。"""
from __future__ import annotations

import json
import re

from figgie.engine.types import Action, Bid, Cancel, CancelAll, Offer, Side, suit_from_code

_THINK = re.compile(r"<think>.*?</think>", re.S)


def _price(v: object) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError("bad price")
    p = float(v)
    if p != int(p):
        raise ValueError("bad price")
    return int(p)


def _one(item: dict) -> Action | None:
    kind = str(item.get("type", "")).lower()
    if kind == "pass":
        return None
    if kind == "cancel_all":
        return CancelAll()
    suit = suit_from_code(item["suit"])
    if kind == "cancel":
        return Cancel(suit, Side(str(item["side"]).lower()))
    price = _price(item["price"])
    if kind == "bid":
        return Bid(suit, price)
    if kind == "offer":
        return Offer(suit, price)
    if kind == "buy":
        return Bid(suit, price, ioc=True)
    if kind == "sell":
        return Offer(suit, price, ioc=True)
    raise ValueError(f"unknown action type {kind!r}")


def parse_actions(text: str) -> tuple[list[Action], bool]:
    t = _THINK.sub("", text or "")
    start = t.find("{")
    if start < 0:
        return [], False
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except json.JSONDecodeError:
        return [], False
    items = obj.get("actions") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return [], False
    out: list[Action] = []
    ok = True
    for it in items:
        try:
            if not isinstance(it, dict):
                raise ValueError("not an object")
            a = _one(it)
        except (ValueError, KeyError, TypeError):
            ok = False
            continue
        if a is not None:
            out.append(a)
    return out, ok
