"""把观测写成提示词。只包含该席位能看到的信息。"""
from __future__ import annotations

from collections.abc import Sequence

from figgie.engine.observation import Observation
from figgie.engine.types import SUIT_CODE, Suit

SYSTEM_PROMPT = """You are playing Figgie, a card-trading game, and you want to finish with as much cash as possible.
Rules:
- Suits are S, C, H, D. Of the 40 cards, one suit has 12 cards, one has 8, and two have 10.
- The goal suit is the same color as the 12-card suit (S and C are black, H and D are red), so it has 8 or 10 cards.
- At the end, every goal-suit card pays $10, and the rest of the $200 pot goes to whoever holds the most goal-suit cards (split on ties). Other cards are worth nothing.
- Each suit has at most one best bid and one best offer. A new bid must be higher than the best bid; a new offer must be lower than the best offer.
- A bid at or above the best offer trades immediately at the offer price (and an offer at or below the best bid trades at the bid price).
- After any trade, every bid and offer in every suit is cleared.
Reply with JSON only, no explanation, in this form:
{"actions": [ ... ]}
Each action is one of:
{"type": "bid", "suit": "H", "price": 7}
{"type": "offer", "suit": "H", "price": 12}
{"type": "buy", "suit": "H", "price": <the current best offer>}
{"type": "sell", "suit": "H", "price": <the current best bid>}
{"type": "cancel", "suit": "H", "side": "bid"}
{"type": "cancel_all"}
{"type": "pass"}
Use at most 3 actions."""


def _hand(h: Sequence[int]) -> str:
    return " ".join(f"{SUIT_CODE[s]}:{h[s]}" for s in Suit)


def build_messages(obs: Observation, names: Sequence[str], hint: list[float] | None = None) -> list[dict]:
    me = obs.seat

    def who(p: int) -> str:
        return "you" if p == me else names[p]

    lines = [
        f"Time left: {obs.time_left_s:.0f}s",
        f"Your hand: {_hand(obs.hand)}. Your cash: ${obs.chips[me]}.",
        "Order book:",
    ]
    last: dict[int, int] = {}
    trades = []
    for e in reversed(obs.events):
        if e.kind == "trade":
            last.setdefault(int(e.suit), e.price)
            if len(trades) < 10:
                trades.append(f"{SUIT_CODE[e.suit]} @{e.price} {who(e.other)} -> {who(e.player)}")
    for s in Suit:
        b, o = obs.bids[s], obs.offers[s]
        bid = f"bid {b.price} ({who(b.player)})" if b else "no bid"
        off = f"offer {o.price} ({who(o.player)})" if o else "no offer"
        lst = f"last trade {last[int(s)]}" if int(s) in last else "no trades yet"
        lines.append(f"  {SUIT_CODE[s]}: {bid} / {off} / {lst}")
    lines.append("Players (cards, cash): " + ", ".join(
        f"{who(p)} {obs.card_counts[p]} cards ${obs.chips[p]}" for p in range(len(obs.chips))))
    lines.append("Recent trades (newest first): " + ("; ".join(trades) if trades else "none"))
    if hint is not None:
        lines.append("Hint, P(goal) from your starting hand: " + " ".join(
            f"{SUIT_CODE[s]} {hint[s]:.2f}" for s in Suit))
    lines.append("What do you do now?")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n".join(lines)}]
