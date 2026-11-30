"""PPO（带动作掩码），纯 CPU，单进程内多环境批量前向。"""
from __future__ import annotations

import csv
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from figgie.engine.types import GameConfig

from .actions import ACTION_SPACE
from .env import FiggieEnv


class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    """被屏蔽的动作 logits 置为 -1e9，永远不会被采样。"""
    return Categorical(logits=logits.masked_fill(~mask, -1e9))


@dataclass
class PPOConfig:
    total_steps: int = 2_000_000
    num_envs: int = 8
    rollout_len: int = 256
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 1024
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    shaping: bool = False
    seed: int = 0
    decision_ticks: int = 2
    opponents: list[str] | None = None
    game_cfg: GameConfig = field(default_factory=GameConfig)


def save_checkpoint(net: PolicyNet, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), **meta}, path)


def load_policy(path: Path) -> tuple[PolicyNet, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    net = PolicyNet(meta["obs_dim"], meta["n_actions"], meta["hidden"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, meta


def train(cfg: PPOConfig, out_path: Path, log_path: Path, verbose: bool = False) -> PolicyNet:
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)
    out_path, log_path = Path(out_path), Path(log_path)
    envs = [FiggieEnv(opponents=cfg.opponents, cfg=cfg.game_cfg, decision_ticks=cfg.decision_ticks,
                      shaping=cfg.shaping, seed=cfg.seed * 1000 + i) for i in range(cfg.num_envs)]
    first = [e.reset() for e in envs]
    obs = np.stack([o for o, _ in first])
    masks = np.stack([i["mask"] for _, i in first])
    obs_dim, n_act = envs[0].observation_size, envs[0].n_actions
    net = PolicyNet(obs_dim, n_act, cfg.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    T, N = cfg.rollout_len, cfg.num_envs
    updates = max(1, math.ceil(cfg.total_steps / (T * N)))
    recent = deque(maxlen=100)
    episodes, steps, t0 = 0, 0, time.perf_counter()
    meta = {"obs_dim": obs_dim, "n_actions": n_act, "hidden": cfg.hidden, "decision_ticks": cfg.decision_ticks,
            "num_players": cfg.game_cfg.num_players, "action_space": ACTION_SPACE}

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["steps", "episodes", "mean_pnl_last100", "policy_loss", "value_loss", "entropy", "seconds"])
        for u in range(updates):
            for g in opt.param_groups:  # 学习率线性衰减
                g["lr"] = cfg.lr * (1 - u / updates)
            b_obs = np.zeros((T, N, obs_dim), np.float32)
            b_mask = np.zeros((T, N, n_act), bool)
            b_act = np.zeros((T, N), np.int64)
            b_logp = np.zeros((T, N), np.float32)
            b_val = np.zeros((T, N), np.float32)
            b_rew = np.zeros((T, N), np.float32)
            b_done = np.zeros((T, N), np.float32)
            for t in range(T):
                with torch.no_grad():
                    logits, v = net(torch.from_numpy(obs))
                    dist = masked_categorical(logits, torch.from_numpy(masks))
                    a = dist.sample()
                    lp = dist.log_prob(a)
                b_obs[t], b_mask[t], b_act[t], b_logp[t], b_val[t] = obs, masks, a.numpy(), lp.numpy(), v.numpy()
                for i, env in enumerate(envs):
                    o, r, done, _, info = env.step(int(a[i]))
                    b_rew[t, i], b_done[t, i] = r, float(done)
                    if done:
                        recent.append(info["pnl"])
                        episodes += 1
                        o, info = env.reset()
                    obs[i], masks[i] = o, info["mask"]
            steps += T * N
            with torch.no_grad():
                _, next_v = net(torch.from_numpy(obs))
            # GAE
            adv = np.zeros((T, N), np.float32)
            last = np.zeros(N, np.float32)
            nv = next_v.numpy()
            for t in reversed(range(T)):
                nonterm = 1.0 - b_done[t]
                nxt = nv if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + cfg.gamma * nxt * nonterm - b_val[t]
                last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                adv[t] = last
            ret = adv + b_val
            f_obs = torch.from_numpy(b_obs.reshape(T * N, -1))
            f_mask = torch.from_numpy(b_mask.reshape(T * N, -1))
            f_act = torch.from_numpy(b_act.reshape(-1))
            f_logp = torch.from_numpy(b_logp.reshape(-1))
            f_adv = torch.from_numpy(adv.reshape(-1))
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            f_ret = torch.from_numpy(ret.reshape(-1))
            pl = vl = ent = 0.0
            for _ in range(cfg.epochs):
                perm = torch.randperm(T * N)
                for s in range(0, T * N, cfg.minibatch):
                    idx = perm[s:s + cfg.minibatch]
                    logits, v = net(f_obs[idx])
                    dist = masked_categorical(logits, f_mask[idx])
                    ratio = torch.exp(dist.log_prob(f_act[idx]) - f_logp[idx])
                    a_ = f_adv[idx]
                    p_loss = -torch.min(ratio * a_, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_).mean()
                    v_loss = 0.5 * ((f_ret[idx] - v) ** 2).mean()
                    e = dist.entropy().mean()
                    loss = p_loss + cfg.vf_coef * v_loss - cfg.ent_coef * e
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                    opt.step()
                    pl, vl, ent = p_loss.item(), v_loss.item(), e.item()
            mean_pnl = float(np.mean(recent)) if recent else float("nan")
            writer.writerow([steps, episodes, f"{mean_pnl:.3f}", f"{pl:.4f}", f"{vl:.4f}", f"{ent:.4f}",
                             f"{time.perf_counter() - t0:.0f}"])
            fh.flush()
            if verbose and (u % 10 == 0 or u == updates - 1):
                print(f"[{u + 1}/{updates}] steps={steps} episodes={episodes} mean_pnl(last100)={mean_pnl:+.2f} "
                      f"entropy={ent:.3f} {time.perf_counter() - t0:.0f}s", flush=True)
            if (u + 1) % 50 == 0:  # 定期存档，训练中断也有可用模型
                save_checkpoint(net, out_path, meta)
    save_checkpoint(net, out_path, meta)
    return net
