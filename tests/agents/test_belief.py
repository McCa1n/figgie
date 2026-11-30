import pytest

from figgie.agents.belief import card_values, goal_probs, posterior
from figgie.engine.deck import all_deck_configs
from figgie.engine.types import Suit


def test_empty_hand_is_uniform():
    post = posterior([0, 0, 0, 0])
    assert post == pytest.approx([1 / 12] * 12)
    assert goal_probs(post) == pytest.approx([0.25] * 4)
    assert card_values(post) == pytest.approx([65 / 12] * 4)


def test_six_spades_points_to_clubs():
    gp = goal_probs(posterior([6, 1, 2, 1]))
    assert gp[Suit.CLUBS] == pytest.approx(9_240_000 / 15_170_400)
    assert gp[Suit.SPADES] == pytest.approx(1_764_000 / 15_170_400)


def test_impossible_configs_get_zero():
    post = posterior([9, 1, 0, 0])
    assert sum(post) == pytest.approx(1)
    for p, d in zip(post, all_deck_configs()):
        if d.counts[Suit.SPADES] < 9:
            assert p == 0
