import copy
import random

import numpy as np
import pytest
import torch

from figgie.agents.registry import make_agent
from figgie.engine.deck import all_deck_configs
from figgie.engine.game import Game
from figgie.engine.types import GameConfig
from figgie.ml.dataset import generate_dataset
from figgie.ml.train_goal import train_goal
from figgie.rl.lstm2.actions import N_SUB, action_mask, decode
from figgie.rl.lstm2.agent import LSTM2Agent
from figgie.rl.lstm2.env import LSTM2Env
from figgie.rl.lstm2.features import Encoder2, obs_dim2
from figgie.rl.lstm2.ppo import Config, train
from figgie.rl.lstm2.vec import SubprocVecEnv
from tests.helpers import make_obs, start_info


def test_every_unmasked_sub_action_is_accepted_by_engine():
    g = Game([make_agent("random", seed=i) for i in range(4)], seed=11)
    rng, checked = random.Random(0), 0
    mv_buy = [12.0, 15.0, 5.0, 3.0]
    mv_sell = [10.0, 11.0, 6.0, 4.0]
    while not g.done:
        g.step()
        if rng.random() < 0.2:
            obs = g.observe(0)
            mask = action_mask(obs, mv_buy, mv_sell)
            assert mask.shape == (4, N_SUB) and mask[:, 0].all()
            for s in range(4):
                for k in np.flatnonzero(mask[s]):
                    subs = [0, 0, 0, 0]
                    subs[s] = int(k)
                    m = copy.deepcopy(g.market)
                    for a in decode(subs, obs, mv_buy, mv_sell):
                        assert m.apply(0, a, g.tick) is None, (s, k, a)
                    checked += 1
    assert checked > 200


def test_encoder2_dims_and_gbdt_source(tmp_path):
    enc = Encoder2(4, goal_source="tracker")
    enc.reset(start_info(hand=(3, 3, 2, 2)))
    x, ev = enc.encode_with_ev(make_obs(hand=(3, 3, 2, 2)))
    assert x.shape == (obs_dim2(4),) and np.isfinite(x).all()
    assert sum(ev.goal) == pytest.approx(1.0, abs=1e-5)

    ds = tmp_path / "ds.npz"
    gm = tmp_path / "g.joblib"
    generate_dataset(games=2, every=8, workers=1, seed=0, duration_s=8.0, out_path=ds, verbose=False)
    train_goal(data_path=ds, out_path=gm, report_path=tmp_path / "rep.json", max_iter=5, verbose=False)
    enc_g = Encoder2(4, goal_source="gbdt", goal_model_path=str(gm))
    enc_g.reset(start_info(hand=(3, 3, 2, 2)))
    xg, evg = enc_g.encode_with_ev(make_obs(hand=(3, 3, 2, 2)))
    assert xg.shape == (obs_dim2(4),) and np.isfinite(xg).all()
    assert sum(evg.goal) == pytest.approx(1.0, abs=1e-5)


def test_env_episode_reward_equals_pnl():
    env = LSTM2Env(seed=1, shaping=True, opponents=["bayes", "long_suit", "random"])
    obs, info = env.reset(seed=1)
    assert obs.shape == (obs_dim2(4),) and info["mask"].shape == (4, N_SUB)
    assert all_deck_configs()[info["deck"]] == env.game.deck
    rng, total, steps, done = np.random.default_rng(0), 0.0, 0, False
    while not done:
        subs = [int(rng.choice(np.flatnonzero(info["mask"][s]))) for s in range(4)]
        obs, r, done, _, info = env.step(subs)
        total += r
        steps += 1
    assert steps == 480 and total == pytest.approx(info["pnl"] / 100, abs=1e-5)


def test_subproc_vec_env_smoke():
    env_kwargs = {
        "opponents": ["random", "bayes", "long_suit"],
        "cfg": GameConfig(duration_s=8.0),
        "decision_ticks": 2,
        "shaping": True,
        "goal_source": "tracker",
    }
    with SubprocVecEnv(num_workers=2, envs_per_worker=2, env_kwargs=env_kwargs, seed=3) as vec:
        obs, mask, deck, opp = vec.reset()
        assert obs.shape == (4, obs_dim2(4))
        assert mask.shape == (4, 4, N_SUB)
        assert deck.shape == (4,) and opp.shape == (4, 3, 4)
        vec.set_pool({"random": 1.0})
        rng = np.random.default_rng(0)
        seen_pnls = []
        for _ in range(20):
            acts = np.array([[int(rng.choice(np.flatnonzero(mask[i, s]))) for s in range(4)] for i in range(4)])
            obs, rew, done, mask, deck, opp, pnls = vec.step(acts)
            assert obs.shape == (4, obs_dim2(4))
            assert rew.shape == (4,) and done.shape == (4,)
            seen_pnls.extend(pnls)
        assert len(seen_pnls) >= 4


def test_train_smoke_and_agent_plays(tmp_path):
    out = tmp_path / "lstm2.pt"
    log = tmp_path / "train2.csv"
    train(
        Config(
            total_steps=256,
            num_workers=1,
            envs_per_worker=2,
            rollout_len=32,
            env_minibatch=2,
            max_hours=None,
            league_dir=str(tmp_path / "league"),
            game_cfg=GameConfig(duration_s=8.0),
            opponents=["random", "bayes", "long_suit"],
        ),
        out,
        log,
    )
    header = log.read_text().splitlines()[0]
    assert "steps_per_s" in header and "aux_goal_acc" in header
    agent = LSTM2Agent(model_path=str(out))
    rec = Game(
        [agent] + [make_agent("random", seed=i) for i in range(3)],
        GameConfig(duration_s=8.0),
        seed=0,
    ).run()
    assert rec.beliefs[0] is not None and sum(rec.beliefs[0]) == pytest.approx(1.0, abs=1e-5)
    assert rec.agent_stats[0]["errors"] == 0
