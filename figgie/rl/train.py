"""命令行：python -m figgie.rl.train --total-steps 2000000 --num-envs 8"""
from __future__ import annotations

import argparse
from pathlib import Path

from .ppo import PPOConfig, train


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train the PPO Figgie agent")
    ap.add_argument("--total-steps", type=int, default=2_000_000)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--rollout-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--shaping", action="store_true", help="reward mark-to-model value changes each step")
    ap.add_argument("--opponents", default=None, help="fixed comma-separated opponents (default: sample from pool)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/rl/ppo.pt")
    ap.add_argument("--log", default="models/rl/train_log.csv")
    a = ap.parse_args(argv)
    cfg = PPOConfig(total_steps=a.total_steps, num_envs=a.num_envs, rollout_len=a.rollout_len, lr=a.lr,
                    ent_coef=a.ent_coef, shaping=a.shaping, seed=a.seed,
                    opponents=a.opponents.split(",") if a.opponents else None)
    train(cfg, Path(a.out), Path(a.log), verbose=True)
    print(f"saved model to {a.out}")


if __name__ == "__main__":
    main()
