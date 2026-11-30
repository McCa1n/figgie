import random

from figgie.engine.deck import all_deck_configs, deal
from figgie.engine.types import GameConfig, Suit, same_color, suit_from_code


def test_same_color_pairs():
    assert same_color(Suit.SPADES) == Suit.CLUBS
    assert same_color(Suit.DIAMONDS) == Suit.HEARTS


def test_suit_from_code():
    assert suit_from_code("h") == Suit.HEARTS
    assert suit_from_code("spades") == Suit.SPADES
    assert suit_from_code("♦") == Suit.DIAMONDS


def test_twelve_deck_configs():
    cfgs = all_deck_configs()
    assert len(cfgs) == 12 and len(set(cfgs)) == 12
    for d in cfgs:
        assert sorted(d.counts) == [8, 10, 10, 12]
        assert d.goal == same_color(d.long_suit)
        assert d.counts[d.goal] in (8, 10)


def test_game_config_values():
    c4, c5 = GameConfig(), GameConfig(num_players=5)
    assert (c4.ante, c4.hand_size, c4.num_ticks, c4.starting_chips, c4.pot) == (50, 10, 960, 350, 200)
    assert (c5.ante, c5.hand_size) == (40, 8)


def test_deal_uses_whole_deck():
    deck, hands = deal(GameConfig(), random.Random(1))
    assert len(hands) == 4 and all(sum(h) == 10 for h in hands)
    assert tuple(sum(h[s] for h in hands) for s in range(4)) == deck.counts


def test_deal_deterministic_and_covers_all_configs():
    assert deal(GameConfig(), random.Random(7)) == deal(GameConfig(), random.Random(7))
    assert len({deal(GameConfig(), random.Random(i))[0] for i in range(500)}) == 12
