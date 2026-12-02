"""循环 PPO v2（多进程采样 + EV 动作/特征 + 历史快照自博弈联赛）。"""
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

from ..lstm.model import GOAL_OF_DECK, LSTMPolicy, masked_dist
from .actions import N_SUB
from .env import DEFAULT_BASE_POOL, LSTM2Env, build_league_pool
from .features import FEATURE_VERSION
from .vec import SubprocVecEnv

KIND = "lstm-v2"


@dataclass
class Config:
    total_steps: int = 30_000_000
    num_workers: int = 12
    envs_per_worker: int = 4
    rollout_len: int = 128
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 4
    env_minibatch: int = 8
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    aux_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    shaping: bool = True
    seed: int = 0
    decision_ticks: int = 2
    goal_source: str = "tracker"
    goal_model_path: str | None = None
    max_hours: float | None = 2.5
    league_dir: str = "models/rl/lstm2_league"
    league_interval: int = 100
    league_keep: int = 5
    opponents: list[str] | None = None
    game_cfg: GameConfig = field(default_factory=GameConfig)


def save(net: LSTMPolicy, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": net.state_dict(), **meta}, tmp)
    tmp.replace(path)


class _LocalVecEnv:
    """num_workers <= 1 时的进程内回退实现，方便单测快速运行。"""

    def __init__(self, num_envs: int, env_kwargs: dict, seed: int = 0) -> None:
        self.envs = [LSTM2Env(**{**env_kwargs, "seed": seed * 1000 + i}) for i in range(num_envs)]
        self.num_envs = num_envs
        self.observation_size = self.envs[0].observation_size
        self.n_sub = self.envs[0].n_sub

    def reset(self):
        obs_l, mask_l, deck_l, opp_l = [], [], [], []
        for e in self.envs:
            o, info = e.reset()
            obs_l.append(o)
            mask_l.append(info["mask"])
            deck_l.append(info["deck"])
            opp_l.append(info["opp_hands"])
        return np.stack(obs_l), np.stack(mask_l), np.asarray(deck_l, np.int64), np.stack(opp_l)

    def step(self, actions: np.ndarray):
        obs_l, rew_l, done_l, mask_l, deck_l, opp_l, pnls = [], [], [], [], [], [], []
        for i, e in enumerate(self.envs):
            o, r, done, _, info = e.step(actions[i])
            if done:
                pnls.append(float(info["pnl"]))
                o, info = e.reset()
            obs_l.append(o)
            rew_l.append(r)
            done_l.append(float(done))
            mask_l.append(info["mask"])
            deck_l.append(info["deck"])
            opp_l.append(info["opp_hands"])
        return (
            np.stack(obs_l), np.asarray(rew_l, np.float32), np.asarray(done_l, np.float32),
            np.stack(mask_l), np.asarray(deck_l, np.int64), np.stack(opp_l), pnls,
        )

    def set_pool(self, pool: dict[str, float]) -> None:
        for e in self.envs:
            e.set_pool(pool)

    def close(self) -> None:
        pass


def train(cfg: Config, out_path: Path, log_path: Path, verbose: bool = False) -> LSTMPolicy:
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)
    out_path, log_path = Path(out_path), Path(log_path)
    league_dir = Path(cfg.league_dir)
    n_opp = cfg.game_cfg.num_players - 1
    N = max(1, cfg.num_workers) * cfg.envs_per_worker
    T = cfg.rollout_len

    env_kwargs = {
        "opponents": cfg.opponents,
        "cfg": cfg.game_cfg,
        "decision_ticks": cfg.decision_ticks,
        "shaping": cfg.shaping,
        "pool": build_league_pool([], DEFAULT_BASE_POOL),
        "goal_source": cfg.goal_source,
        "goal_model_path": cfg.goal_model_path,
    }
    vec = (
        SubprocVecEnv(cfg.num_workers, cfg.envs_per_worker, env_kwargs, seed=cfg.seed)
        if cfg.num_workers > 1
        else _LocalVecEnv(N, env_kwargs, seed=cfg.seed)
    )

    try:
        obs, mask, deck, opp_hands = vec.reset()
        D = vec.observation_size
        net = LSTMPolicy(D, cfg.hidden, n_opp)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
        state = net.initial_state(N)
        next_start = np.ones(N, np.float32)
        updates = max(1, math.ceil(cfg.total_steps / (T * N)))
        recent: deque = deque(maxlen=100)
        snapshots: list[Path] = []
        episodes, steps, t0 = 0, 0, time.perf_counter()
        max_s = None if cfg.max_hours is None else cfg.max_hours * 3600.0
        meta = {
            "obs_dim": D,
            "hidden": cfg.hidden,
            "decision_ticks": cfg.decision_ticks,
            "num_players": cfg.game_cfg.num_players,
            "n_sub": N_SUB,
            "kind": KIND,
            "goal_source": cfg.goal_source,
            "feature_version": FEATURE_VERSION,
        }

        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "steps", "episodes", "mean_pnl_last100", "policy_loss", "value_loss",
                "entropy", "aux_loss", "aux_goal_acc", "steps_per_s", "seconds",
            ])
            for u in range(updates):
                elapsed = time.perf_counter() - t0
                progress = u / updates
                if max_s is not None and max_s > 0:
                    progress = max(progress, elapsed / max_s)
                    if elapsed >= max_s:
                        break
                for g in opt.param_groups:
                    g["lr"] = cfg.lr * max(0.0, 1.0 - progress)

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
                    b_mask[t], b_deck[t] = mask, deck
                    b_opp[t] = opp_hands / 10.0
                    with torch.no_grad():
                        logits, v, _, _, state = net.step(
                            torch.from_numpy(obs), state, torch.from_numpy(next_start)
                        )
                        dist = masked_dist(logits, torch.from_numpy(b_mask[t]))
                        a = dist.sample()
                        b_logp[t] = dist.log_prob(a).sum(-1).numpy()
                    b_act[t], b_val[t] = a.numpy(), v.numpy()
                    obs, rew, done, mask, deck, opp_hands, pnls = vec.step(b_act[t])
                    b_rew[t], b_done[t] = rew, done
                    if pnls:
                        recent.extend(pnls)
                        episodes += len(pnls)
                    next_start = done.copy()

                steps += T * N
                with torch.no_grad():
                    _, next_v, _, _, _ = net.step(
                        torch.from_numpy(obs), state, torch.from_numpy(next_start)
                    )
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
                tens = {
                    k: torch.from_numpy(v)
                    for k, v in dict(
                        obs=b_obs, mask=b_mask, act=b_act, logp=b_logp,
                        start=b_start, deck=b_deck, opp=b_opp,
                    ).items()
                }
                stats = []
                mb_size = min(cfg.env_minibatch, N)
                for _ in range(cfg.epochs):
                    for mb in torch.randperm(N).split(mb_size):
                        st = (h0[mb], c0[mb])
                        outs = []
                        for t in range(T):
                            lg, v, dl, hp, st = net.step(tens["obs"][t, mb], st, tens["start"][t, mb])
                            outs.append((lg, v, dl, hp))
                        lg, v, dl, hp = (torch.stack(x) for x in zip(*outs))
                        dist = masked_dist(lg, tens["mask"][:, mb])
                        logp = dist.log_prob(tens["act"][:, mb]).sum(-1)
                        ratio = torch.exp(logp - tens["logp"][:, mb])
                        a_ = adv_t[:, mb]
                        p_loss = -torch.min(
                            ratio * a_, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_
                        ).mean()
                        v_loss = 0.5 * ((ret[:, mb] - v) ** 2).mean()
                        ent = dist.entropy().sum(-1).mean()
                        deck_t = tens["deck"][:, mb]
                        aux = (
                            F.cross_entropy(dl.reshape(-1, 12), deck_t.reshape(-1))
                            + F.mse_loss(hp, tens["opp"][:, mb])
                        )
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
                dt = max(1e-6, time.perf_counter() - t0)
                sps = steps / dt
                w.writerow([
                    steps, episodes, f"{mean_pnl:.3f}", f"{pl:.4f}", f"{vl:.4f}", f"{en:.4f}",
                    f"{ax:.4f}", f"{ac:.3f}", f"{sps:.0f}", f"{dt:.0f}",
                ])
                fh.flush()
                if verbose and (u % 10 == 0 or u == updates - 1):
                    print(
                        f"[{u + 1}/{updates}] steps={steps} ep={episodes} pnl(100)={mean_pnl:+.2f} "
                        f"ent={en:.2f} aux_acc={ac:.0%} {sps:.0f} steps/s {dt:.0f}s",
                        flush=True,
                    )
                if (u + 1) % 50 == 0:
                    save(net, out_path, meta)
                if cfg.opponents is None and cfg.league_interval > 0 and (u + 1) % cfg.league_interval == 0:
                    snap_path = league_dir / f"snap_{u + 1:05d}.pt"
                    save(net, snap_path, meta)
                    snapshots.append(snap_path)
                    while len(snapshots) > cfg.league_keep:
                        old = snapshots.pop(0)
                        old.unlink(missing_ok=True)
                    vec.set_pool(build_league_pool(snapshots, DEFAULT_BASE_POOL))
        save(net, out_path, meta)
        return net
    finally:
        vec.close()
