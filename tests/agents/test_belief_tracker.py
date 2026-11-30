import pytest

from figgie.agents.belief import BeliefTracker, goal_probs, posterior
from figgie.engine.deck import all_deck_configs
from figgie.engine.types import Event, Side, Suit

S, C, H, D = Suit


def trade(buyer, seller, suit, price=7, tick=0):
    return [Event(tick, "trade", buyer, suit, Side.BID, price, seller), Event(tick, "clear")]


def quote(player, suit, side, price, tick=0):
    return Event(tick, "quote", player, suit, side, price)


def test_no_evidence_equals_static_posterior():
    t = BeliefTracker(seat=0, hand=(6, 1, 2, 1), num_players=4)
    assert t.posterior() == pytest.approx(posterior((6, 1, 2, 1)))
    assert t.update([]) is False


def test_revealed_card_rules_out_impossible_decks():
    t = BeliefTracker(seat=0, hand=(8, 1, 1, 0), num_players=4, flow_weight=0.0)
    assert t.update(trade(buyer=2, seller=1, suit=S)) is True  # 对手卖出一张 ♠：♠ 至少 9 张
    for p, d in zip(t.posterior(), all_deck_configs()):
        if d.counts[S] == 8:
            assert p == 0
    assert sum(t.posterior()) == pytest.approx(1)


def test_reselling_a_known_card_is_not_new_evidence():
    t = BeliefTracker(seat=0, hand=(3, 3, 2, 2), num_players=4, flow_weight=0.0)
    t.update(trade(buyer=2, seller=1, suit=H))
    once = t.posterior()
    ev = trade(buyer=2, seller=1, suit=H) + trade(buyer=3, seller=2, suit=H, tick=1)  # 2 号把买来的那张转卖
    t2 = BeliefTracker(seat=0, hand=(3, 3, 2, 2), num_players=4, flow_weight=0.0)
    t2.update(ev)
    assert t2.revealed == [0, 0, 1, 0] and t2.posterior() == pytest.approx(once)


def test_my_own_sale_is_not_revealed_evidence():
    t = BeliefTracker(seat=0, hand=(3, 3, 2, 2), num_players=4, flow_weight=0.0)
    t.update(trade(buyer=1, seller=0, suit=C) + trade(buyer=2, seller=1, suit=C, tick=1))
    assert t.revealed == [0, 0, 0, 0]


def test_high_bids_raise_and_cheap_offers_lower_goal_probability():
    hand = (3, 3, 2, 2)
    base = goal_probs(posterior(hand))
    up = BeliefTracker(seat=0, hand=hand, num_players=4)
    up.update([quote(1, H, Side.BID, 14), quote(2, H, Side.BID, 16)])
    assert up.goal_probs()[H] > base[H] + 0.1
    down = BeliefTracker(seat=0, hand=hand, num_players=4)
    down.update([quote(1, H, Side.OFFER, 2), quote(2, H, Side.OFFER, 3)])
    assert down.goal_probs()[H] < base[H] - 0.05


def test_bid_spam_from_one_player_counts_once():
    a = BeliefTracker(seat=0, hand=(3, 3, 2, 2), num_players=4)
    a.update([quote(1, H, Side.BID, 10)])
    b = BeliefTracker(seat=0, hand=(3, 3, 2, 2), num_players=4)
    b.update([quote(1, H, Side.BID, p) for p in range(1, 11)])
    assert b.goal_probs() == pytest.approx(a.goal_probs())


def test_my_own_quotes_are_ignored():
    t = BeliefTracker(seat=0, hand=(3, 3, 2, 2), num_players=4)
    assert t.update([quote(0, H, Side.BID, 20)]) is False
    assert t.goal_probs() == pytest.approx(goal_probs(posterior((3, 3, 2, 2))))


def test_update_is_incremental():
    events = [quote(1, H, Side.BID, 12)]
    t = BeliefTracker(seat=0, hand=(3, 3, 2, 2), num_players=4)
    t.update(events)
    first = t.goal_probs()
    assert t.update(events) is False and t.goal_probs() == first
    events.append(quote(2, D, Side.BID, 15))
    assert t.update(events) is True and t.goal_probs() != first
