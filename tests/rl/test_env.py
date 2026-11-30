import numpy as np
import pytest

from figgie.rl.env import FiggieEnv
from figgie.rl.features import obs_dim


@pytest.mark.parametrize("shaping", [False, True])
def test_episode_length_and_reward_sum(shaping):
    env = FiggieEnv(shaping=shaping, seed=1)
    obs, info = env.reset(seed=1)
    assert obs.shape == (obs_dim(4),) == (66,)
    rng, total, steps, done = np.random.default_rng(0), 0.0, 0, False
    while not done:
        a = rng.choice(np.flatnonzero(info["mask"]))
        obs, r, done, _, info = env.step(int(a))
        total += r
        steps += 1
        assert np.isfinite(obs).all()
    assert steps == 480 and total == pytest.approx(info["pnl"] / 100, abs=1e-6)


def test_trade_flow_features_track_buyer():
    from figgie.agents.base import GameStartInfo
    from figgie.engine.types import Event, GameConfig, Side, Suit
    from figgie.rl.features import FeatureEncoder
    from tests.helpers import make_obs

    enc = FeatureEncoder(4)
    enc.reset(GameStartInfo(0, 4, GameConfig(), ("a", "b", "c", "d"), (3, 3, 2, 2)))
    ev = [Event(0, "trade", 1, Suit.HEARTS, Side.BID, 7, 2), Event(0, "clear")]
    enc.encode(make_obs(events=ev))
    assert enc.flow[1][Suit.HEARTS] == 1 and enc.flow[2][Suit.HEARTS] == -1
