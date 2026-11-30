from figgie.agents.belief import card_values, goal_probs, posterior
from figgie.agents.registry import make_agent
from figgie.engine.types import Bid, Offer, Quote, Suit
from tests.helpers import make_obs, start_info

S, C, H, D = Suit
HAND = (6, 1, 2, 1)


def started(name):
    a = make_agent(name, seed=0)
    a.on_game_start(start_info(hand=HAND))
    return a


def test_bayes_belief_matches_posterior():
    assert started("bayes").belief() == goal_probs(posterior(HAND))


def test_bayes_lifts_cheap_offer_and_hits_rich_bid():
    a = started("bayes")
    offers = [None] * 4
    offers[C] = Quote(1, 3)
    assert a.act(make_obs(hand=HAND, offers=tuple(offers)))[0] == Bid(C, 3, ioc=True)
    bids = [None] * 4
    bids[S] = Quote(2, 20)
    assert a.act(make_obs(hand=HAND, bids=tuple(bids)))[0] == Offer(S, 20, ioc=True)


def test_quotes_never_cross_own_value():
    v = card_values(posterior(HAND))
    for name in ("bayes", "market_maker"):
        for x in started(name).act(make_obs(hand=HAND)):
            if isinstance(x, Bid) and not x.ioc:
                assert x.price <= v[x.suit]
            if isinstance(x, Offer) and not x.ioc:
                assert x.price >= v[x.suit]


def test_sniper_only_takes():
    a = started("sniper")
    assert a.act(make_obs(hand=HAND)) == []
    offers = [None] * 4
    offers[C] = Quote(1, 2)
    assert a.act(make_obs(hand=HAND, offers=tuple(offers))) == [Bid(C, 2, ioc=True)]


def test_value_bots_update_beliefs_from_order_flow():
    from figgie.engine.types import Event, Side

    flow = [Event(0, "quote", 1, H, Side.BID, 14), Event(0, "quote", 2, H, Side.BID, 16)]
    for name in ("bayes", "market_maker", "sniper"):
        a = started(name)
        before = a.belief()[H]
        a.act(make_obs(hand=HAND, events=flow))
        assert a.belief()[H] > before + 0.05, name


def test_bayes_static_ignores_order_flow():
    from figgie.engine.types import Event, Side

    a = started("bayes_static")
    before = a.belief()
    a.act(make_obs(hand=HAND, events=[Event(0, "quote", 1, H, Side.BID, 16)]))
    assert a.belief() == before
