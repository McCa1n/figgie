from figgie.engine.market import Market
from figgie.engine.types import Bid, Cancel, CancelAll, Offer, Quote, Side, Suit, Trade

S, C, H, D = Suit


def mk(chips=(300, 300, 300, 300)):
    hands = [[3, 3, 2, 2], [2, 2, 3, 3], [3, 2, 3, 2], [2, 3, 2, 0]]
    return Market([list(h) for h in hands], list(chips))


def test_bid_must_strictly_improve():
    m = mk()
    assert m.apply(0, Bid(S, 5), 0) is None and m.bids[S] == Quote(0, 5)
    assert m.apply(1, Bid(S, 5), 0) == "not_improving"
    assert m.apply(1, Bid(S, 6), 0) is None and m.bids[S] == Quote(1, 6)


def test_offer_must_strictly_improve():
    m = mk()
    assert m.apply(0, Offer(C, 9), 0) is None
    assert m.apply(1, Offer(C, 9), 0) == "not_improving"
    assert m.apply(1, Offer(C, 8), 0) is None and m.offers[C] == Quote(1, 8)


def test_crossing_bid_trades_at_resting_offer_price():
    m = mk()
    m.apply(1, Offer(H, 9), 0)
    assert m.apply(0, Bid(H, 12), 3) is None
    assert m.trades[-1] == Trade(3, H, 9, 0, 1)
    assert (m.hands[0][H], m.hands[1][H], m.chips[0], m.chips[1]) == (3, 2, 291, 309)
    assert m.last_price[H] == 9


def test_crossing_offer_trades_at_resting_bid_price():
    m = mk()
    m.apply(2, Bid(S, 7), 0)
    assert m.apply(0, Offer(S, 4), 1) is None
    assert m.trades[-1] == Trade(1, S, 7, 2, 0)


def test_any_trade_clears_every_quote():
    m = mk()
    m.apply(0, Bid(S, 5), 0)
    m.apply(1, Offer(D, 9), 0)
    m.apply(2, Offer(H, 6), 0)
    m.apply(3, Bid(H, 6), 1)
    assert all(q is None for q in m.bids + m.offers)
    assert [e.kind for e in m.events] == ["quote", "quote", "quote", "trade", "clear"]


def test_self_cross_rejected():
    m = mk()
    m.apply(0, Offer(S, 8), 0)
    assert m.apply(0, Bid(S, 9), 0) == "self_cross" and m.trades == []


def test_limits():
    m = mk(chips=(5, 300, 300, 300))
    assert m.apply(0, Bid(S, 6), 0) == "insufficient_chips"
    assert m.apply(3, Offer(D, 5), 0) == "no_card"
    assert m.apply(1, Bid(S, 0), 0) == "bad_price"


def test_ioc_unfilled_is_not_posted():
    m = mk()
    assert m.apply(0, Bid(S, 8, ioc=True), 0) == "ioc_unfilled" and m.bids[S] is None
    m.apply(1, Offer(S, 8), 0)
    assert m.apply(0, Bid(S, 8, ioc=True), 1) is None and len(m.trades) == 1


def test_cancel_rules():
    m = mk()
    m.apply(0, Bid(S, 5), 0)
    assert m.apply(1, Cancel(S, Side.BID), 0) == "not_owner"
    assert m.apply(0, Cancel(S, Side.BID), 0) is None and m.bids[S] is None
    assert m.apply(0, Cancel(S, Side.BID), 0) == "nothing_to_cancel"


def test_cancel_all_only_mine():
    m = mk()
    m.apply(0, Bid(S, 5), 0)
    m.apply(0, Offer(C, 9), 0)
    m.apply(1, Bid(H, 4), 0)
    assert m.apply(0, CancelAll(), 1) is None
    assert m.bids[S] is None and m.offers[C] is None and m.bids[H] == Quote(1, 4)
