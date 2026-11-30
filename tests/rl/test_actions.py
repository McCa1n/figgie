import copy
import random

from figgie.agents.belief import card_values, posterior
from figgie.agents.registry import make_agent
from figgie.engine.game import Game
from figgie.engine.types import Bid, Offer, Suit
from figgie.rl.actions import N_ACTIONS, action_mask, decode


def test_unmasked_actions_are_never_rejected():
    g = Game([make_agent("random", seed=i) for i in range(4)], seed=11)
    rng, checked = random.Random(0), 0
    while not g.done:
        g.step()
        if rng.random() < 0.2:
            obs = g.observe(0)
            vals = card_values(posterior(g.initial_hands[0]))
            for idx in [i for i, ok in enumerate(action_mask(obs, vals)) if ok]:
                m = copy.deepcopy(g.market)
                for a in decode(idx, obs, vals):
                    assert m.apply(0, a, g.tick) is None, (idx, a)
                checked += 1
    assert checked > 100 and N_ACTIONS == 42


def test_quote_levels_are_relative_to_value():
    from tests.helpers import make_obs

    vals = [2.4, 13.3, 3.0, 4.0]
    obs = make_obs(hand=(6, 1, 2, 1))
    c = 2 + int(Suit.CLUBS) * 10
    assert [decode(c + k, obs, vals)[0] for k in (4, 5, 6)] == [Bid(Suit.CLUBS, 13), Bid(Suit.CLUBS, 11), Bid(Suit.CLUBS, 8)]
    assert [decode(c + k, obs, vals)[0] for k in (7, 8, 9)] == [Offer(Suit.CLUBS, 15), Offer(Suit.CLUBS, 17), Offer(Suit.CLUBS, 20)]
    assert not action_mask(obs, vals)[2 + int(Suit.SPADES) * 10 + 6]  # 2.4-6 < 1，价格非法被屏蔽
