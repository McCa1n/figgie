"""统计：复式赛制下按副牌聚合，给出 95% 置信区间。"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from figgie.engine.game import GameRecord


# 95% 双侧 t 分位数（df <= 30 查表；更大时逐步逼近 1.96）
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
         2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
         2.045, 2.042]


def t975(df: int) -> float:
    if df <= 30:
        return _T975[df - 1]
    if df <= 40:
        return 2.021
    if df <= 60:
        return 2.000
    if df <= 120:
        return 1.980
    return 1.960


@dataclass
class AgentStats:
    label: str
    games: int
    mean_pnl: float
    ci_low: float | None   # 少于 2 副牌时没有区间
    ci_high: float | None
    win_rate: float
    trades_per_game: float
    goal_share: float
    goal_guess_acc: float | None
    counters: dict = field(default_factory=dict)  # 每局平均：errors / rejections / LLM 的 calls、parse_failures


def make_labels(names: list[str]) -> list[str]:
    seen: dict[str, int] = defaultdict(int)
    out = []
    for n in names:
        seen[n] += 1
        out.append(n if seen[n] == 1 else f"{n}#{seen[n]}")
    return out


def summarize(records: list[GameRecord]) -> list[AgentStats]:
    if not records:
        return []
    names = records[0].names
    n = len(names)
    by_deal: dict[int, list[list[float]]] = defaultdict(list)
    wins = [0.0] * n
    trades = [0] * n
    share = [0.0] * n
    guess_hit = [0] * n
    guess_cnt = [0] * n
    counters: list[dict[str, float]] = [defaultdict(float) for _ in range(n)]
    for r in records:
        pnl = r.settlement.pnl
        by_deal[r.seed].append(pnl)
        top = max(pnl)
        winners = [i for i in range(n) if abs(pnl[i] - top) < 1e-9]
        for i in winners:
            wins[i] += 1 / len(winners)
        for e in r.events:
            if e.kind == "trade":
                trades[e.player] += 1
                trades[e.other] += 1
        for i, c in enumerate(r.agent_stats[:n]):
            for k, v in (c or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    counters[i][k] += v
        goal = r.settlement.goal
        goal_total = sum(h[goal] for h in r.final_hands)
        for i in range(n):
            share[i] += r.final_hands[i][goal] / goal_total if goal_total else 0.0
            b = r.beliefs[i]
            if b is not None:
                guess_cnt[i] += 1
                guess_hit[i] += int(max(range(4), key=lambda s: b[s]) == goal)
    games = len(records)
    out = []
    for i, label in enumerate(make_labels(names)):
        deal_means = [statistics.fmean(p[i] for p in pnls) for pnls in by_deal.values()]
        mean = statistics.fmean(deal_means)
        d = len(deal_means)
        half = t975(d - 1) * statistics.stdev(deal_means) / math.sqrt(d) if d >= 2 else None
        out.append(AgentStats(
            label=label, games=games, mean_pnl=mean,
            ci_low=None if half is None else mean - half, ci_high=None if half is None else mean + half,
            win_rate=wins[i] / games, trades_per_game=trades[i] / games, goal_share=share[i] / games,
            goal_guess_acc=guess_hit[i] / guess_cnt[i] if guess_cnt[i] else None,
            counters={k: v / games for k, v in counters[i].items()},
        ))
    return out
