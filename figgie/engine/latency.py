"""反应延迟：在第 t 拍做出的决定，在第 t+L 拍执行。"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from figgie.agents.base import Agent

# 实时模式的四档反应速度（秒）
SPEED_PRESETS: dict[str, float] = {"instant": 0.0, "0.5": 0.5, "1": 1.0, "2": 2.0}


@dataclass
class LatencyPolicy:
    seconds: list[float]                       # 每个席位的基础反应时间
    tick_ms: int = 250
    jitter: float = 0.3                        # ±30% 随机抖动
    human_seats: frozenset[int] = frozenset()  # 人类席位无延迟

    def sample(self, seat: int, rng: random.Random) -> int:
        if seat in self.human_seats:
            return 0
        base = self.seconds[seat]
        if base <= 0:
            return rng.randint(0, 1)  # 即时档：0~1 拍
        ticks = base * 1000 / self.tick_ms * rng.uniform(1 - self.jitter, 1 + self.jitter)
        return max(1, round(ticks))


def live_latency(speed: str, agents: list[Agent], human_seat: int | None, tick_ms: int) -> LatencyPolicy:
    """按档位生成实时模式的延迟；agent.reaction_s 非 None 时单独覆盖。"""
    if speed not in SPEED_PRESETS:
        raise ValueError(f"Unknown bot speed: {speed!r}")
    base = SPEED_PRESETS[speed]
    seconds = [a.reaction_s if a.reaction_s is not None else base for a in agents]
    humans = frozenset({human_seat}) if human_seat is not None else frozenset()
    return LatencyPolicy(seconds=seconds, tick_ms=tick_ms, human_seats=humans)
