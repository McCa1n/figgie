"""盘口规则与成交。

每个花色只保留最优一档买价和卖价；新报价必须严格改善；
交叉按挂单价成交；任何成交后清空所有花色的所有挂单。
"""
from __future__ import annotations

from collections.abc import Sequence

from .types import (
    Action, Bid, Cancel, CancelAll, Event, Offer, Quote, Side, Suit, Trade,
)

REJECT_REASONS = (
    "bad_price", "insufficient_chips", "no_card", "self_cross", "not_improving",
    "ioc_unfilled", "nothing_to_cancel", "not_owner", "bad_action",
)


def validate(
    player: int,
    action: Action,
    hand: Sequence[int],
    chips: int,
    bids: Sequence[Quote | None],
    offers: Sequence[Quote | None],
) -> str | None:
    """纯校验，不改状态。返回 None 表示会被接受，否则返回拒绝原因码。"""
    if isinstance(action, Bid):
        if not isinstance(action.price, int) or action.price < 1:
            return "bad_price"
        if action.price > chips:
            return "insufficient_chips"
        off = offers[action.suit]
        if off is not None and action.price >= off.price:
            return "self_cross" if off.player == player else None
        if action.ioc:
            return "ioc_unfilled"
        bid = bids[action.suit]
        if bid is not None and action.price <= bid.price:
            return "not_improving"
        return None
    if isinstance(action, Offer):
        if not isinstance(action.price, int) or action.price < 1:
            return "bad_price"
        if hand[action.suit] < 1:
            return "no_card"
        bid = bids[action.suit]
        if bid is not None and action.price <= bid.price:
            return "self_cross" if bid.player == player else None
        if action.ioc:
            return "ioc_unfilled"
        off = offers[action.suit]
        if off is not None and action.price >= off.price:
            return "not_improving"
        return None
    if isinstance(action, Cancel):
        book = bids if action.side == Side.BID else offers
        q = book[action.suit]
        if q is None:
            return "nothing_to_cancel"
        if q.player != player:
            return "not_owner"
        return None
    if isinstance(action, CancelAll):
        return None
    return "bad_action"


class Market:
    def __init__(self, hands: list[list[int]], chips: list[int]) -> None:
        self.hands = hands
        self.chips = chips
        self.bids: list[Quote | None] = [None] * 4
        self.offers: list[Quote | None] = [None] * 4
        self.last_price: list[int | None] = [None] * 4
        self.events: list[Event] = []
        self.trades: list[Trade] = []

    def check(self, player: int, action: Action) -> str | None:
        return validate(player, action, self.hands[player], self.chips[player], self.bids, self.offers)

    def apply(self, player: int, action: Action, tick: int) -> str | None:
        reason = self.check(player, action)
        if reason is not None:
            return reason
        if isinstance(action, Bid):
            off = self.offers[action.suit]
            if off is not None and action.price >= off.price:
                self._trade(tick, action.suit, off.price, buyer=player, seller=off.player, side=Side.BID)
            else:
                self.bids[action.suit] = Quote(player, action.price)
                self.events.append(Event(tick, "quote", player, action.suit, Side.BID, action.price))
        elif isinstance(action, Offer):
            bid = self.bids[action.suit]
            if bid is not None and action.price <= bid.price:
                self._trade(tick, action.suit, bid.price, buyer=bid.player, seller=player, side=Side.OFFER)
            else:
                self.offers[action.suit] = Quote(player, action.price)
                self.events.append(Event(tick, "quote", player, action.suit, Side.OFFER, action.price))
        elif isinstance(action, Cancel):
            self._remove(tick, action.suit, action.side)
        elif isinstance(action, CancelAll):
            for s in Suit:
                for side, book in ((Side.BID, self.bids), (Side.OFFER, self.offers)):
                    q = book[s]
                    if q is not None and q.player == player:
                        self._remove(tick, s, side)
        return None

    def _remove(self, tick: int, suit: Suit, side: Side) -> None:
        book = self.bids if side == Side.BID else self.offers
        q = book[suit]
        assert q is not None
        book[suit] = None
        self.events.append(Event(tick, "cancel", q.player, suit, side, q.price))

    def _trade(self, tick: int, suit: Suit, price: int, buyer: int, seller: int, side: Side) -> None:
        self.hands[buyer][suit] += 1
        self.hands[seller][suit] -= 1
        self.chips[buyer] -= price
        self.chips[seller] += price
        self.last_price[suit] = price
        self.trades.append(Trade(tick, suit, price, buyer, seller))
        self.events.append(Event(tick, "trade", buyer, suit, side, price, seller))
        self.bids = [None] * 4
        self.offers = [None] * 4
        self.events.append(Event(tick, "clear"))
