"""循环 PPO（LSTM）+ 辅助任务。

- 采样：每个环境带自己的 LSTM 记忆；一局结束后下一步的 start=1 会清空记忆。
- 更新：记下每段 rollout 开始时的记忆，按环境分小批，沿时间重放整段序列（截断 BPTT）。
- 损失 = PPO 策略损失 + 价值损失 − 熵奖励 + aux_coef ×（牌堆分类交叉熵 + 对手手牌回归误差）。
"""
from __future__ import annotations

import csv
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from figgie.engine.types import GameConfig

from .actions import N_SUB
from .env import LSTMEnv
from .model import GOAL_OF_DECK, LSTMPolicy, masked_dist

KIND = "lstm-v1"


@dataclass
class Config:
    total_steps: int = 5_000_000
    num_envs: int = 8
    rollout_len: int = 128
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 4
    env_minibatch: int = 4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    aux_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    shaping: bool = True
    seed: int = 0
    decision_ticks: int = 2
    opponents: list[str] | None = None
    game_cfg: GameConfig = field(default_factory=GameConfig)


def save(net: LSTMPolicy, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": net.state_dict(), **meta}, tmp)
    tmp.replace(path)  # 原子替换，服务器读取时不会读到半个文件


def load(path: Path) -> tuple[LSTMPolicy, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    if meta.get("kind") != KIND:
        raise ValueError("not an rl_lstm checkpoint (retrain with figgie.rl.lstm.train)")
    net = LSTMPolicy(meta["obs_dim"], meta["hidden"], meta["num_players"] - 1)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, meta


def train(cfg: Config, out_path: Path, log_path: Path, verbose: bool = False) -> LSTMPolicy:
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)
    out_path, log_path = Path(out_path), Path(log_path)
    n_opp = cfg.game_cfg.num_players - 1
    envs = [LSTMEnv(cfg.opponents, cfg.game_cfg, cfg.decision_ticks, cfg.shaping, seed=cfg.seed * 1000 + i)
            for i in range(cfg.num_envs)]
    first = [e.reset() for e in envs]
    obs = np.stack([o for o, _ in first])
    infos = [i for _, i in first]
    D, N, T = envs[0].observation_size, cfg.num_envs, cfg.rollout_len
    net = LSTMPolicy(D, cfg.hidden, n_opp)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    state = net.initial_state(N)
    next_start = np.ones(N, np.float32)
    updates = max(1, math.ceil(cfg.total_steps / (T * N)))
    recent: deque = deque(maxlen=100)
    episodes, steps, t0 = 0, 0, time.perf_counter()
    meta = {"obs_dim": D, "hidden": cfg.hidden, "decision_ticks": cfg.decision_ticks,
            "num_players": cfg.game_cfg.num_players, "n_sub": N_SUB, "kind": KIND}

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["steps", "episodes", "mean_pnl_last100", "policy_loss", "value_loss", "entropy",
                    "aux_loss", "aux_goal_acc", "seconds"])
        for u in range(updates):
            for g in opt.param_groups:
                g["lr"] = cfg.lr * (1 - u / updates)
            b_obs = np.zeros((T, N, D), np.float32)
            b_mask = np.zeros((T, N, 4, N_SUB), bool)
            b_act = np.zeros((T, N, 4), np.int64)
            b_logp = np.zeros((T, N), np.float32)
            b_val = np.zeros((T, N), np.float32)
            b_rew = np.zeros((T, N), np.float32)
            b_done = np.zeros((T, N), np.float32)
            b_start = np.zeros((T, N), np.float32)
            b_deck = np.zeros((T, N), np.int64)
            b_opp = np.zeros((T, N, n_opp, 4), np.float32)
            h0, c0 = state[0].clone(), state[1].clone()
            for t in range(T):
                b_obs[t], b_start[t] = obs, next_start
                b_mask[t] = np.stack([i["mask"] for i in infos])
                b_deck[t] = [i["deck"] for i in infos]
                b_opp[t] = np.stack([i["opp_hands"] for i in infos]) / 10
                with torch.no_grad():
                    logits, v, _, _, state = net.step(torch.from_numpy(obs), state, torch.from_numpy(next_start))
                    dist = masked_dist(logits, torch.from_numpy(b_mask[t]))
                    a = dist.sample()
                    b_logp[t] = dist.log_prob(a).sum(-1).numpy()
                b_act[t], b_val[t] = a.numpy(), v.numpy()
                for i, env in enumerate(envs):
                    o, r, done, _, info = env.step(b_act[t, i])
                    b_rew[t, i], b_done[t, i] = r, float(done)
                    if done:
                        recent.append(info["pnl"])
                        episodes += 1
                        o, info = env.reset()
                    obs[i], infos[i] = o, info
                next_start = b_done[t].copy()
            steps += T * N
            with torch.no_grad():  # 自举价值（不保存这一步的记忆，下段 rollout 会重算）
                _, next_v, _, _, _ = net.step(torch.from_numpy(obs), state, torch.from_numpy(next_start))
            adv = np.zeros((T, N), np.float32)
            last = np.zeros(N, np.float32)
            for t in reversed(range(T)):
                nonterm = 1.0 - b_done[t]
                nxt = next_v.numpy() if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + cfg.gamma * nxt * nonterm - b_val[t]
                last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                adv[t] = last
            ret = torch.from_numpy(adv + b_val)
            adv_t = torch.from_numpy(adv)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
            tens = {k: torch.from_numpy(v) for k, v in dict(obs=b_obs, mask=b_mask, act=b_act, logp=b_logp,
                                                              start=b_start, deck=b_deck, opp=b_opp).items()}
            stats = []
            for _ in range(cfg.epochs):
                for mb in torch.randperm(N).split(cfg.env_minibatch):
                    st = (h0[mb], c0[mb])
                    outs = []
                    for t in range(T):  # 沿时间重放整段序列
                        lg, v, dl, hp, st = net.step(tens["obs"][t, mb], st, tens["start"][t, mb])
                        outs.append((lg, v, dl, hp))
                    lg, v, dl, hp = (torch.stack(x) for x in zip(*outs))
                    dist = masked_dist(lg, tens["mask"][:, mb])
                    logp = dist.log_prob(tens["act"][:, mb]).sum(-1)
                    ratio = torch.exp(logp - tens["logp"][:, mb])
                    a_ = adv_t[:, mb]
                    p_loss = -torch.min(ratio * a_, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_).mean()
                    v_loss = 0.5 * ((ret[:, mb] - v) ** 2).mean()
                    ent = dist.entropy().sum(-1).mean()
                    deck_t = tens["deck"][:, mb]
                    aux = F.cross_entropy(dl.reshape(-1, 12), deck_t.reshape(-1)) + \
                        F.mse_loss(hp, tens["opp"][:, mb])
                    loss = p_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent + cfg.aux_coef * aux
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                    opt.step()
                    with torch.no_grad():
                        goal_pred = (dl.softmax(-1) @ GOAL_OF_DECK).argmax(-1)
                        acc = (goal_pred == GOAL_OF_DECK[deck_t].argmax(-1)).float().mean()
                    stats.append((p_loss.item(), v_loss.item(), ent.item(), aux.item(), acc.item()))
            pl, vl, en, ax, ac = np.mean(stats, axis=0)
            mean_pnl = float(np.mean(recent)) if recent else float("nan")
            w.writerow([steps, episodes, f"{mean_pnl:.3f}", f"{pl:.4f}", f"{vl:.4f}", f"{en:.4f}", f"{ax:.4f}",
                        f"{ac:.3f}", f"{time.perf_counter() - t0:.0f}"])
            fh.flush()
            if verbose and (u % 10 == 0 or u == updates - 1):
                print(f"[{u + 1}/{updates}] steps={steps} episodes={episodes} mean_pnl(last100)={mean_pnl:+.2f} "
                      f"entropy={en:.2f} aux_goal_acc={ac:.0%} {time.perf_counter() - t0:.0f}s", flush=True)
            if (u + 1) % 50 == 0:
                save(net, out_path, meta)
    save(net, out_path, meta)
    return net
