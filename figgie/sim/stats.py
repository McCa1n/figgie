"""统计：复式赛制下按副牌聚合，给出 95% 置信区间。"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass

from figgie.engine.game import GameRecord


@dataclass
class AgentStats:
    label: str
    games: int
    mean_pnl: float
    ci_low: float
    ci_high: float
    win_rate: float
    trades_per_game: float
    goal_share: float
    goal_guess_acc: float | None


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
        half = 1.96 * statistics.stdev(deal_means) / math.sqrt(len(deal_means)) if len(deal_means) >= 2 else 0.0
        out.append(AgentStats(
            label=label, games=games, mean_pnl=mean, ci_low=mean - half, ci_high=mean + half,
            win_rate=wins[i] / games, trades_per_game=trades[i] / games, goal_share=share[i] / games,
            goal_guess_acc=guess_hit[i] / guess_cnt[i] if guess_cnt[i] else None,
        ))
    return out
