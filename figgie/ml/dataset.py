"""生成目标花色预测数据集：多进程跑混合阵容对局，按固定间隔提取 GoalFeatureState 特征。"""
from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from figgie.agents.registry import get_spec, make_agent
from figgie.engine.game import Game
from figgie.engine.types import GameConfig

from .features import FEATURE_NAMES, FEATURE_VERSION, GoalFeatureState

DATA_POOL: dict[str, float] = {
    "bayes": 0.20,
    "bayes_static": 0.10,
    "long_suit": 0.15,
    "market_maker": 0.15,
    "sniper": 0.10,
    "random": 0.05,
    "ev_bot": 0.15,
    "rl_lstm": 0.10,
}


def _active_pool() -> tuple[list[str], list[float]]:
    names, weights = [], []
    for k, w in DATA_POOL.items():
        try:
            ok = bool(get_spec(k).available())
        except Exception:
            ok = False
        if ok:
            names.append(k)
            weights.append(w)
    return names, weights


def _run_chunk(args: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """顶层 worker 函数（兼容 Windows spawn）：模拟一批对局并返回拼接后的数组。"""
    gids, seed, every, duration_s, pool_names, pool_weights = args
    cfg = GameConfig(num_players=4, duration_s=duration_s)
    n = cfg.num_players
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    gs: list[np.ndarray] = []
    ts: list[np.ndarray] = []

    for gid in gids:
        rng = random.Random(seed * 1_000_003 + gid)
        names = rng.choices(pool_names, weights=pool_weights, k=n)
        agents = [make_agent(nm, seed=rng.randrange(1 << 30)) for nm in names]
        game = Game(agents, cfg, seed=seed + gid, rotation=gid % n, names=names)
        states = [GoalFeatureState(i, game.initial_hands[i], n, cfg.pot) for i in range(n)]

        game_rows: list[np.ndarray] = []
        game_t: list[float] = []
        while not game.done:
            if game.tick % every == 0:
                t_val = game.tick / max(1, cfg.num_ticks)
                for seat in range(n):
                    obs = game.observe(seat)
                    states[seat].update(obs)
                    game_rows.append(states[seat].rows(obs))
                    game_t.extend([t_val] * 4)
            game.step()

        rec = game.finish()
        goal = int(rec.settlement.goal)
        if not game_rows:
            continue
        x_g = np.concatenate(game_rows, axis=0)
        n_groups = len(game_rows)
        y_one = np.array([1 if s == goal else 0 for s in range(4)], dtype=np.int8)
        xs.append(x_g)
        ys.append(np.tile(y_one, n_groups))
        gs.append(np.full(len(x_g), gid, dtype=np.int32))
        ts.append(np.asarray(game_t, dtype=np.float32))

    if not xs:
        f = len(FEATURE_NAMES)
        return (
            np.zeros((0, f), np.float32),
            np.zeros((0,), np.int8),
            np.zeros((0,), np.int32),
            np.zeros((0,), np.float32),
        )
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(ts)


def generate_dataset(
    games: int = 6000,
    every: int = 24,
    workers: int = 1,
    seed: int = 0,
    duration_s: float = 240.0,
    out_path: Path = Path("data/ml/goal_v1.npz"),
    verbose: bool = True,
) -> Path:
    pool_names, pool_weights = _active_pool()
    if not pool_names:
        raise RuntimeError("No available agents in DATA_POOL")

    chunk_size = max(1, min(50, (games + max(1, workers) - 1) // max(1, workers)))
    chunks = [list(range(i, min(games, i + chunk_size))) for i in range(0, games, chunk_size)]
    tasks = [(c, seed, every, duration_s, pool_names, pool_weights) for c in chunks]

    t0 = time.perf_counter()
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = [None] * len(tasks)
    if workers <= 1:
        for i, task in enumerate(tasks):
            parts[i] = _run_chunk(task)
            if verbose and ((i + 1) % 5 == 0 or i + 1 == len(tasks)):
                done_g = sum(len(chunks[j]) for j in range(i + 1))
                print(f"[dataset] {done_g}/{games} games ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        done_g = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_chunk, t): i for i, t in enumerate(tasks)}
            for k, f in enumerate(as_completed(futs), start=1):
                idx = futs[f]
                parts[idx] = f.result()
                done_g += len(chunks[idx])
                if verbose and (k % 10 == 0 or k == len(tasks)):
                    print(f"[dataset] {done_g}/{games} games ({time.perf_counter() - t0:.1f}s)", flush=True)

    valid_parts = [p for p in parts if p is not None and len(p[0]) > 0]
    X = np.concatenate([p[0] for p in valid_parts], axis=0)
    y = np.concatenate([p[1] for p in valid_parts], axis=0)
    game_id = np.concatenate([p[2] for p in valid_parts], axis=0)
    t = np.concatenate([p[3] for p in valid_parts], axis=0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        X=X,
        y=y,
        game_id=game_id,
        t=t,
        feature_version=np.array(FEATURE_VERSION),
        feature_names=np.array(FEATURE_NAMES),
    )
    tmp.replace(out_path)
    if verbose:
        mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[dataset] saved {X.shape[0]} rows x {X.shape[1]} cols to {out_path} ({mb:.1f} MB, {time.perf_counter() - t0:.1f}s)",
              flush=True)
    return out_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate GBDT goal-prediction dataset")
    ap.add_argument("--games", type=int, default=6000)
    ap.add_argument("--every", type=int, default=24)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration-s", type=float, default=240.0)
    ap.add_argument("--out", default="data/ml/goal_v1.npz")
    args = ap.parse_args(argv)
    generate_dataset(
        games=args.games,
        every=args.every,
        workers=args.workers,
        seed=args.seed,
        duration_s=args.duration_s,
        out_path=Path(args.out),
    )


if __name__ == "__main__":
    main()
