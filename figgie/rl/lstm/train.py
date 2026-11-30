"""命令行：python -m figgie.rl.lstm.train --total-steps 5000000"""
from __future__ import annotations

import argparse
from pathlib import Path

from .ppo import Config, train


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train the LSTM Figgie agent (rl_lstm)")
    ap.add_argument("--total-steps", type=int, default=5_000_000)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--aux-coef", type=float, default=0.5)
    ap.add_argument("--no-shaping", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/rl/lstm.pt")
    ap.add_argument("--log", default="models/rl/train_lstm.csv")
    a = ap.parse_args(argv)
    cfg = Config(total_steps=a.total_steps, num_envs=a.num_envs, rollout_len=a.rollout_len, lr=a.lr,
                 ent_coef=a.ent_coef, aux_coef=a.aux_coef, shaping=not a.no_shaping, seed=a.seed)
    train(cfg, Path(a.out), Path(a.log), verbose=True)
    print(f"saved model to {a.out}")


if __name__ == "__main__":
    main()
