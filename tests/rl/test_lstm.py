import copy
import random

import numpy as np
import pytest
import torch

from figgie.agents.registry import make_agent
from figgie.engine.deck import all_deck_configs
from figgie.engine.game import Game
from figgie.engine.types import Event, GameConfig, Side, Suit
from figgie.rl.lstm.actions import N_SUB, action_mask, decode
from figgie.rl.lstm.env import LSTMEnv
from figgie.rl.lstm.features import Encoder, obs_dim
from figgie.rl.lstm.model import LSTMPolicy, masked_dist
from tests.helpers import make_obs, start_info

H = Suit.HEARTS


# ---- 动作：每个花色各选一个子动作，一次决策最多 8 个引擎动作 ----
def test_every_unmasked_sub_action_is_accepted_by_engine():
    g = Game([make_agent("random", seed=i) for i in range(4)], seed=11)
    rng, checked = random.Random(0), 0
    vals = [10.0, 12.0, 5.0, 3.0]
    while not g.done:
        g.step()
        if rng.random() < 0.2:
            obs = g.observe(0)
            mask = action_mask(obs, vals)
            assert mask.shape == (4, N_SUB) and mask[:, 0].all()
            for s in range(4):
                for k in np.flatnonzero(mask[s]):
                    subs = [0, 0, 0, 0]
                    subs[s] = int(k)
                    m = copy.deepcopy(g.market)
                    for a in decode(subs, obs, vals):
                        assert m.apply(0, a, g.tick) is None, (s, k, a)
                    checked += 1
    assert checked > 200


def test_decode_puts_takes_first_and_caps_at_eight():
    from figgie.engine.types import Quote

    offers = [Quote(1, 30)] * 4
    bids = [Quote(2, 1)] * 4
    obs = make_obs(hand=(3, 3, 2, 2), bids=tuple(bids), offers=tuple(offers))
    acts = decode([13, 13, 13, 1], obs, [10.0] * 4)  # 三个花色双边报价 + 一个吃单
    assert len(acts) <= 8 and acts[0].ioc


# ---- 特征：原始数据 + 实时信念 + 自身状态 ----
def test_encoder_shape_and_belief_moves_with_order_flow():
    enc = Encoder(4)
    enc.reset(start_info(hand=(3, 3, 2, 2)))
    x0 = enc.encode(make_obs(hand=(3, 3, 2, 2)))
    assert x0.shape == (obs_dim(4),) and np.isfinite(x0).all()
    before = enc.tracker.goal_probs()[H]
    x1 = enc.encode(make_obs(hand=(3, 3, 2, 2), events=[Event(0, "quote", 1, H, Side.BID, 16)]))
    assert enc.tracker.goal_probs()[H] > before and not np.allclose(x0, x1)


def test_step_deltas_only_cover_new_events():
    enc = Encoder(4)
    enc.reset(start_info(hand=(3, 3, 2, 2)))
    ev = [Event(0, "trade", 1, H, Side.BID, 9, 2), Event(0, "clear")]
    a = enc.encode(make_obs(events=ev))
    b = enc.encode(make_obs(events=ev))  # 没有新事件：本步增量清零
    sl = enc.delta_slice
    assert np.abs(a[sl]).sum() > 0 and np.abs(b[sl]).sum() == 0


# ---- 环境：辅助任务的标签（真实牌堆、对手当前手牌）只进 info，不进观测 ----
def test_env_episode_reward_and_aux_targets():
    env = LSTMEnv(seed=1, shaping=True, opponents=["bayes", "long_suit", "random"])
    obs, info = env.reset(seed=1)
    assert obs.shape == (obs_dim(4),) and info["mask"].shape == (4, N_SUB)
    deck = all_deck_configs()[info["deck"]]
    assert deck == env.game.deck
    assert info["opp_hands"].shape == (3, 4) and info["opp_hands"].sum() == 30
    rng, total, steps, done = np.random.default_rng(0), 0.0, 0, False
    while not done:
        subs = [int(rng.choice(np.flatnonzero(info["mask"][s]))) for s in range(4)]
        obs, r, done, _, info = env.step(subs)
        total += r
        steps += 1
    assert steps == 480 and total == pytest.approx(info["pnl"] / 100, abs=1e-6)


# ---- 网络：LSTM，episode 开始处重置记忆；被屏蔽的子动作永远不会被采样 ----
def test_policy_resets_memory_at_episode_start():
    net = LSTMPolicy(obs_dim(4))
    x = torch.randn(1, obs_dim(4))
    h = net.initial_state(1)
    _, _, _, _, h1 = net.step(x, h)
    out_reset = net.step(x, h1, start=torch.ones(1))
    out_fresh = net.step(x, h, start=torch.zeros(1))
    assert torch.allclose(out_reset[0], out_fresh[0])


def test_masked_sub_actions_never_sampled():
    logits = torch.zeros(1, 4, N_SUB)
    mask = torch.zeros(1, 4, N_SUB, dtype=torch.bool)
    mask[..., 0] = True
    mask[0, 2, 5] = True
    samples = masked_dist(logits, mask).sample((500,))
    assert set(samples[:, 0, 0].tolist()) == {0} and set(samples[:, 0, 2].tolist()) <= {0, 5}


# ---- 训练冒烟 + agent 上桌 ----
def test_train_smoke_and_agent_plays(tmp_path):
    from figgie.rl.lstm.agent import LSTMAgent
    from figgie.rl.lstm.ppo import Config, train

    out = tmp_path / "lstm.pt"
    train(Config(total_steps=512, num_envs=2, rollout_len=32, env_minibatch=2,
                 game_cfg=GameConfig(duration_s=8.0), opponents=["random", "bayes", "long_suit"]),
          out, tmp_path / "log.csv")
    header = (tmp_path / "log.csv").read_text().splitlines()[0]
    assert "aux_loss" in header and "aux_goal_acc" in header
    agent = LSTMAgent(model_path=str(out))
    rec = Game([agent] + [make_agent("random", seed=i) for i in range(3)], GameConfig(duration_s=8.0), seed=0).run()
    assert rec.beliefs[0] is not None and sum(rec.beliefs[0]) == pytest.approx(1, abs=1e-5)
