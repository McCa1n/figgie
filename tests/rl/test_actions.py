import copy
import random

from figgie.agents.registry import make_agent
from figgie.engine.game import Game
from figgie.rl.actions import N_ACTIONS, action_mask, decode


def test_unmasked_actions_are_never_rejected():
    g = Game([make_agent("random", seed=i) for i in range(4)], seed=11)
    rng, checked = random.Random(0), 0
    while not g.done:
        g.step()
        if rng.random() < 0.2:
            obs = g.observe(0)
            for idx in [i for i, ok in enumerate(action_mask(obs)) if ok]:
                m = copy.deepcopy(g.market)
                for a in decode(idx, obs):
                    assert m.apply(0, a, g.tick) is None, (idx, a)
                checked += 1
    assert checked > 100 and N_ACTIONS == 42
