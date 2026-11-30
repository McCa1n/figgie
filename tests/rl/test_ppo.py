import torch

from figgie.agents.registry import make_agent
from figgie.engine.game import Game
from figgie.engine.types import GameConfig
from figgie.rl.agent import RLAgent
from figgie.rl.ppo import PPOConfig, masked_categorical, train


def test_masked_actions_never_sampled():
    logits = torch.zeros(1, 5)
    mask = torch.tensor([[True, False, True, False, False]])
    samples = masked_categorical(logits, mask).sample((1000,)).flatten().tolist()
    assert set(samples) <= {0, 2}


def test_train_smoke_and_agent_plays(tmp_path):
    out = tmp_path / "ppo.pt"
    train(PPOConfig(total_steps=1024, num_envs=2, rollout_len=64, minibatch=64,
                    game_cfg=GameConfig(duration_s=8.0)), out, tmp_path / "log.csv")
    assert out.exists() and (tmp_path / "log.csv").read_text().count("\n") >= 2
    agents = [RLAgent(model_path=str(out))] + [make_agent("random", seed=i) for i in range(3)]
    assert Game(agents, GameConfig(duration_s=8.0), seed=0).run().settlement is not None


def test_agent_rejects_checkpoint_from_other_action_space(tmp_path):
    import pytest

    from figgie.rl.ppo import PolicyNet, save_checkpoint

    path = tmp_path / "old.pt"
    save_checkpoint(PolicyNet(66, 42), path, {"obs_dim": 66, "n_actions": 42, "hidden": 128, "decision_ticks": 2})
    with pytest.raises(ValueError, match="action space"):
        RLAgent(model_path=str(path))
