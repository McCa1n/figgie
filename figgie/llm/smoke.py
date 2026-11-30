"""真实模型冒烟测试：python -m figgie.llm.smoke [--dtype float32|bfloat16|auto]
首次运行会从 Hugging Face 下载模型权重（Qwen3-1.7B 约 4 GB）。"""
from __future__ import annotations

import argparse
import time

from figgie.agents.registry import make_agent
from figgie.engine.game import Game

from .backend import DEFAULT_MODEL, TransformersBackend
from .parse import parse_actions
from .prompt import build_messages


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Time one real LLM decision")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16"])
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args(argv)

    game = Game([make_agent("bayes", seed=i) for i in range(4)], seed=1)
    for _ in range(40):
        game.step()
    msgs = build_messages(game.observe(0), game.names)
    backend = TransformersBackend(a.model, dtype=a.dtype, local_files_only=False)  # 这里允许下载
    t0 = time.perf_counter()
    backend._load()
    print(f"model loaded in {time.perf_counter() - t0:.1f}s ({a.model}, dtype={a.dtype})")
    for i in range(a.repeat):
        t0 = time.perf_counter()
        text = backend.generate(msgs)
        dt = time.perf_counter() - t0
        actions, ok = parse_actions(text)
        print(f"[{i + 1}] {dt:.2f}s  ok={ok}  actions={actions}\n    raw: {text.strip()[:200]!r}")


if __name__ == "__main__":
    main()
