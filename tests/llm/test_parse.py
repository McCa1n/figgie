from figgie.engine.types import Bid, Cancel, CancelAll, Offer, Side, Suit
from figgie.llm.parse import parse_actions


def test_parse_basic_and_aliases():
    acts, ok = parse_actions('{"actions":[{"type":"buy","suit":"H","price":9},{"type":"offer","suit":"spades","price":12}]}')
    assert ok and acts == [Bid(Suit.HEARTS, 9, ioc=True), Offer(Suit.SPADES, 12)]


def test_parse_strips_think_and_fences():
    acts, ok = parse_actions('<think>hmm</think>\n```json\n{"actions":[{"type":"cancel_all"}]}\n```')
    assert ok and acts == [CancelAll()]


def test_parse_bad_items_flagged():
    acts, ok = parse_actions('{"actions":[{"type":"bid","suit":"X","price":3},{"type":"cancel","suit":"C","side":"bid"}]}')
    assert not ok and acts == [Cancel(Suit.CLUBS, Side.BID)]


def test_parse_pass_is_ok_and_empty():
    assert parse_actions('{"actions":[{"type":"pass"}]}') == ([], True)


def test_parse_garbage():
    assert parse_actions("I would buy hearts") == ([], False)
