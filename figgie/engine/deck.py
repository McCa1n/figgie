"""牌堆构成与发牌。"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .types import GameConfig, Suit, same_color


@dataclass(frozen=True)
class DeckConfig:
    long_suit: Suit   # 12 张的花色
    short_suit: Suit  # 8 张的花色

    @property
    def counts(self) -> tuple[int, int, int, int]:
        return tuple(  # type: ignore[return-value]
            12 if s == self.long_suit else 8 if s == self.short_suit else 10 for s in Suit
        )

    @property
    def goal(self) -> Suit:
        return same_color(self.long_suit)


_ALL = tuple(DeckConfig(l, s) for l in Suit for s in Suit if s != l)


def all_deck_configs() -> list[DeckConfig]:
    """12 种等概率构成，顺序固定。"""
    return list(_ALL)


def deal(cfg: GameConfig, rng: random.Random) -> tuple[DeckConfig, list[list[int]]]:
    """随机选构成并发牌，每手为四花色张数。"""
    long_suit = rng.choice(list(Suit))
    short_suit = rng.choice([s for s in Suit if s != long_suit])
    deck = DeckConfig(long_suit, short_suit)
    cards = [s for s in Suit for _ in range(deck.counts[s])]
    rng.shuffle(cards)
    hands = []
    for p in range(cfg.num_players):
        h = [0, 0, 0, 0]
        for c in cards[p * cfg.hand_size:(p + 1) * cfg.hand_size]:
            h[c] += 1
        hands.append(h)
    return deck, hands
