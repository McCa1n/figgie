import random

import pytest

from figgie.engine.deck import DeckConfig, deal
from figgie.engine.settle import settle
from figgie.engine.types import GameConfig, Suit


def test_eight_card_goal_single_winner():
    deck = DeckConfig(Suit.SPADES, Suit.CLUBS)  # 目标 ♣，8 张
    hands = [[3, 5, 1, 1], [4, 2, 2, 2], [3, 1, 3, 3], [2, 0, 4, 4]]
    s = settle(deck, hands, [300] * 4, GameConfig())
    assert s.goal == Suit.CLUBS and s.goal_counts == [5, 2, 1, 0]
    assert s.final_chips == pytest.approx([470, 320, 310, 300])
    assert s.pnl == pytest.approx([120, -30, -40, -50])


def test_ten_card_goal_three_way_tie():
    deck = DeckConfig(Suit.HEARTS, Suit.SPADES)  # 目标 ♦，10 张
    hands = [[2, 3, 2, 3], [2, 2, 3, 3], [2, 3, 2, 3], [2, 2, 5, 1]]
    s = settle(deck, hands, [300, 310, 290, 300], GameConfig())
    assert s.bonus_payouts == pytest.approx([100 / 3, 100 / 3, 100 / 3, 0])
    assert s.final_chips == pytest.approx([363.3333, 373.3333, 353.3333, 310], abs=1e-3)
    assert sum(s.final_chips) == pytest.approx(1400)


def test_pnl_sums_to_zero_for_random_deals():
    for seed in range(50):
        cfg = GameConfig(num_players=4 + seed % 2)
        deck, hands = deal(cfg, random.Random(seed))
        s = settle(deck, hands, [cfg.starting_chips - cfg.ante] * cfg.num_players, cfg)
        assert sum(s.pnl) == pytest.approx(0)
