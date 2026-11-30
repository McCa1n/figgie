"""Agent 基类。新增 bot：继承 Agent、实现 act()，再在 registry 注册。"""
from __future__ import annotations

import random
from dataclasses import dataclass

from figgie.engine.deck import DeckConfig
from figgie.engine.observation import Observation
from figgie.engine.settle import Settlement
from figgie.engine.types import Action, GameConfig


@dataclass(frozen=True)
class GameStartInfo:
    seat: int
    num_players: int
    cfg: GameConfig
    names: tuple[str, ...]
    hand: tuple[int, ...]  # 开局手牌


@dataclass(frozen=True)
class GameResult:
    seat: int
    deck: DeckConfig
    initial_hands: list[list[int]]
    final_hands: list[list[int]]
    settlement: Settlement


class Agent:
    name: str = "agent"
    reaction_s: float | None = None   # 实时模式下单独覆盖反应时间（秒）
    measured_latency: bool = False    # True：按实测推理耗时折算延迟（LLM）

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.info: GameStartInfo | None = None
        self.seat: int = -1

    def on_game_start(self, info: GameStartInfo) -> None:
        self.info = info
        self.seat = info.seat

    def act(self, obs: Observation) -> list[Action]:
        return []

    def on_game_end(self, result: GameResult) -> None:
        pass

    def belief(self) -> list[float] | None:
        """可选：按 Suit 索引的 P(该花色是目标)。"""
        return None

    def stats(self) -> dict | None:
        """可选：自报计数（如 LLM 的调用次数、解析失败次数），写进对局记录并汇总到统计。"""
        return None
