"""终局结算。"""
from __future__ import annotations

from dataclasses import dataclass

from .deck import DeckConfig
from .types import GameConfig, Suit

GOAL_CARD_PAYOUT = 10


@dataclass
class Settlement:
    goal: Suit
    goal_counts: list[int]
    card_payouts: list[float]
    bonus_payouts: list[float]
    final_chips: list[float]
    pnl: list[float]


def settle(deck: DeckConfig, hands: list[list[int]], chips: list[int], cfg: GameConfig) -> Settlement:
    """chips 是扣底注、交易后的现金。每张目标牌付 $10，剩余奖金由目标牌最多者平分。"""
    goal = deck.goal
    counts = [h[goal] for h in hands]
    card = [float(GOAL_CARD_PAYOUT * c) for c in counts]
    bonus_total = cfg.pot - GOAL_CARD_PAYOUT * deck.counts[goal]
    top = max(counts)
    winners = [i for i, c in enumerate(counts) if c == top]
    bonus = [bonus_total / len(winners) if i in winners else 0.0 for i in range(len(hands))]
    final = [chips[i] + card[i] + bonus[i] for i in range(len(hands))]
    pnl = [f - cfg.starting_chips for f in final]
    return Settlement(goal, counts, card, bonus, final, pnl)
