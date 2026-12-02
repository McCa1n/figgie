"""命令行：python -m figgie.rl.lstm2.train --total-steps 30000000 --max-hours 2.5"""
from __future__ import annotations

import argparse
from pathlib import Path

from .ppo import Config, train


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train LSTM v2 Figgie agent (rl_lstm2)")
    ap.add_argument("--total-steps", type=int, default=30_000_000)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--envs-per-worker", type=int, default=4)
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--env-minibatch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--aux-coef", type=float, default=0.5)
    ap.add_argument("--goal-source", choices=["tracker", "gbdt"], default="tracker")
    ap.add_argument("--max-hours", type=float, default=2.5)
    ap.add_argument("--no-shaping", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/rl/lstm2.pt")
    ap.add_argument("--log", default="models/rl/train_lstm2.csv")
    ap.add_argument("--league-dir", default="models/rl/lstm2_league")
    a = ap.parse_args(argv)
    cfg = Config(
        total_steps=a.total_steps,
        num_workers=a.num_workers,
        envs_per_worker=a.envs_per_worker,
        rollout_len=a.rollout_len,
        env_minibatch=a.env_minibatch,
        lr=a.lr,
        ent_coef=a.ent_coef,
        aux_coef=a.aux_coef,
        goal_source=a.goal_source,
        max_hours=a.max_hours,
        shaping=not a.no_shaping,
        seed=a.seed,
        league_dir=a.league_dir,
    )
    train(cfg, Path(a.out), Path(a.log), verbose=True)
    print(f"saved model to {a.out}")


if __name__ == "__main__":
    main()
