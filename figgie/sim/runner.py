"""批量对局：复式赛制（每副牌按人数轮换手牌），可多进程。"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed

from figgie.agents.registry import get_spec, make_agent
from figgie.engine.game import Game, GameRecord
from figgie.engine.types import GameConfig


def play_game(agent_names: list[str], seed: int, rotation: int = 0, cfg: GameConfig = GameConfig()) -> GameRecord:
    agents = [make_agent(name, seed=seed * 1000 + rotation * 10 + i) for i, name in enumerate(agent_names)]
    return Game(agents, cfg, seed=seed, rotation=rotation, names=list(agent_names)).run()


def _play(task: tuple) -> GameRecord:  # 顶层函数，Windows spawn 可 pickle
    return play_game(*task)


def run_duplicate(
    agent_names: list[str],
    deals: int,
    seed: int = 0,
    cfg: GameConfig = GameConfig(),
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> list[GameRecord]:
    """第 d 副牌用种子 seed+d，每副牌跑 num_players 个 rotation。返回按 (deal, rotation) 排序。"""
    n = cfg.num_players
    if len(agent_names) != n:
        raise ValueError(f"lineup has {len(agent_names)} agents but the config expects {n}")
    tasks = [(list(agent_names), seed + d, r, cfg) for d in range(deals) for r in range(n)]
    if any(get_spec(name).slow for name in agent_names):
        workers = 1  # LLM 等慢速 agent 每个进程都要加载模型，强制单进程
    results: list[GameRecord | None] = [None] * len(tasks)
    total = len(tasks)
    if workers <= 1:
        for i, t in enumerate(tasks):
            results[i] = _play(t)
            if progress:
                progress(i + 1, total)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_play, t): i for i, t in enumerate(tasks)}
            for done, f in enumerate(as_completed(futures), start=1):
                results[futures[f]] = f.result()
                if progress:
                    progress(done, total)
    return results  # type: ignore[return-value]
