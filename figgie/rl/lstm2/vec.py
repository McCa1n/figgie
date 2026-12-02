"""多进程向量化环境（Windows spawn + Pipe），支持动态更新联赛对手池。"""
from __future__ import annotations

import multiprocessing
import os
from multiprocessing.connection import Connection

import numpy as np

from .env import LSTM2Env


def _worker(conn: Connection, envs_per_worker: int, env_kwargs: dict, worker_seed: int) -> None:
    """顶层 worker 函数：在独立子进程中跑 k 个环境并自动 reset。"""
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass
    envs = [LSTM2Env(**{**env_kwargs, "seed": worker_seed + i}) for i in range(envs_per_worker)]
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs_l, mask_l, deck_l, opp_l = [], [], [], []
                for e in envs:
                    o, info = e.reset()
                    obs_l.append(o)
                    mask_l.append(info["mask"])
                    deck_l.append(info["deck"])
                    opp_l.append(info["opp_hands"])
                conn.send((
                    np.stack(obs_l),
                    np.stack(mask_l),
                    np.asarray(deck_l, np.int64),
                    np.stack(opp_l),
                ))
            elif cmd == "step":
                obs_l, rew_l, done_l, mask_l, deck_l, opp_l, pnls = [], [], [], [], [], [], []
                for i, e in enumerate(envs):
                    o, r, done, _, info = e.step(payload[i])
                    if done:
                        pnls.append(float(info["pnl"]))
                        o, info = e.reset()
                    obs_l.append(o)
                    rew_l.append(r)
                    done_l.append(float(done))
                    mask_l.append(info["mask"])
                    deck_l.append(info["deck"])
                    opp_l.append(info["opp_hands"])
                conn.send((
                    np.stack(obs_l),
                    np.asarray(rew_l, np.float32),
                    np.asarray(done_l, np.float32),
                    np.stack(mask_l),
                    np.asarray(deck_l, np.int64),
                    np.stack(opp_l),
                    pnls,
                ))
            elif cmd == "set_pool":
                for e in envs:
                    e.set_pool(payload)
                conn.send(None)
            elif cmd == "close":
                conn.send(None)
                break
            else:
                raise ValueError(f"Unknown command: {cmd!r}")
    finally:
        conn.close()


class SubprocVecEnv:
    """把 num_workers * envs_per_worker 个环境分布到子进程。"""

    def __init__(self, num_workers: int, envs_per_worker: int, env_kwargs: dict, seed: int = 0) -> None:
        self.num_workers = num_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = num_workers * envs_per_worker
        probe = LSTM2Env(**env_kwargs)
        self.observation_size = probe.observation_size
        self.n_sub = probe.n_sub

        ctx = multiprocessing.get_context("spawn")
        self._parents: list[Connection] = []
        self._procs = []
        for w in range(num_workers):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker,
                args=(child_conn, envs_per_worker, env_kwargs, seed * 10_000 + w * 100),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self._parents.append(parent_conn)
            self._procs.append(p)
        self._closed = False

    def reset(self):
        for c in self._parents:
            c.send(("reset", None))
        res = [c.recv() for c in self._parents]
        return (
            np.concatenate([r[0] for r in res], axis=0),
            np.concatenate([r[1] for r in res], axis=0),
            np.concatenate([r[2] for r in res], axis=0),
            np.concatenate([r[3] for r in res], axis=0),
        )

    def step(self, actions: np.ndarray):
        k = self.envs_per_worker
        for w, c in enumerate(self._parents):
            c.send(("step", actions[w * k:(w + 1) * k]))
        res = [c.recv() for c in self._parents]
        pnls: list[float] = []
        for r in res:
            pnls.extend(r[6])
        return (
            np.concatenate([r[0] for r in res], axis=0),
            np.concatenate([r[1] for r in res], axis=0),
            np.concatenate([r[2] for r in res], axis=0),
            np.concatenate([r[3] for r in res], axis=0),
            np.concatenate([r[4] for r in res], axis=0),
            np.concatenate([r[5] for r in res], axis=0),
            pnls,
        )

    def set_pool(self, pool: dict[str, float]) -> None:
        for c in self._parents:
            c.send(("set_pool", pool))
        for c in self._parents:
            c.recv()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for c in self._parents:
            try:
                c.send(("close", None))
                c.recv()
            except Exception:
                pass
            finally:
                c.close()
        for p in self._procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()

    def __enter__(self) -> SubprocVecEnv:
        return self

    def __exit__(self, *args) -> None:
        self.close()
