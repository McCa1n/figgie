from figgie.agents.registry import make_agent
from figgie.engine.game import Game
from figgie.engine.types import Bid, Offer, Suit
from tests.helpers import make_obs, start_info


def test_random_bots_trade_in_full_game():
    g = Game([make_agent("random", seed=i) for i in range(4)], seed=0)
    g.run()
    assert len(g.market.trades) > 0


def test_long_suit_bids_same_color_of_longest():
    a = make_agent("long_suit", seed=0)
    a.on_game_start(start_info(hand=(5, 2, 2, 1)))
    acts = a.act(make_obs(hand=(5, 2, 2, 1)))
    assert any(isinstance(x, Bid) and x.suit == Suit.CLUBS for x in acts)
    assert not any(isinstance(x, Offer) and x.suit == Suit.CLUBS for x in acts)
