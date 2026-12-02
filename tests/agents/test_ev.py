import math

import pytest

from figgie.agents.belief import posterior
from figgie.agents.ev import evaluate, from_tracker
from figgie.agents.belief import BeliefTracker
from figgie.engine.deck import all_deck_configs
from figgie.engine.types import Event, Suit
from tests.helpers import make_obs

H = Suit.HEARTS


def _post_for_goal_and_count(goal: Suit, count: int) -> list[float]:
    cfgs = all_deck_configs()
    idxs = [i for i, d in enumerate(cfgs) if d.goal == goal and d.counts[goal] == count]
    post = [0.0] * len(cfgs)
    for i in idxs:
        post[i] = 1.0 / len(idxs)
    return post


def test_ev_marginal_value_at_tie_threshold():
    # 后验全部集中在红心 10 张；我 H=4，对手 known H=[4,2,0]，slots 全为 0 → U=0
    post = _post_for_goal_and_count(H, 10)
    hand = [2, 2, 4, 2]
    opp_known = [[0, 0, 4, 0], [0, 0, 2, 0], [0, 0, 0, 0]]
    res = evaluate(post, hand, opp_known, [0, 0, 0], pot=200)
    assert res.mv_buy[H] == pytest.approx(60.0, abs=1e-6)
    assert res.mv_sell[H] == pytest.approx(60.0, abs=1e-6)
    assert res.hand_value == pytest.approx(90.0, abs=1e-6)
    for s in Suit:
        if s != H:
            assert res.mv_buy[s] == pytest.approx(0.0, abs=1e-9)
            assert res.mv_sell[s] == pytest.approx(0.0, abs=1e-9)


def test_ev_marginal_value_when_majority_secured():
    # 我已拿 7 张，对手 known [1,1,1]，U=0 → 再买 1 张只多赚 $10
    post = _post_for_goal_and_count(H, 10)
    hand = [1, 1, 7, 1]
    opp_known = [[0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 1, 0]]
    res = evaluate(post, hand, opp_known, [0, 0, 0], pot=200)
    assert res.mv_buy[H] == pytest.approx(10.0, abs=1e-6)
    assert res.mv_sell[H] == pytest.approx(10.0, abs=1e-6)


def test_ev_uniform_prior_finite_and_non_negative():
    hand = [3, 3, 2, 2]
    post = posterior(hand)
    res = evaluate(post, hand, [[0] * 4] * 3, [10, 10, 10], pot=200)
    assert math.isfinite(res.hand_value) and res.hand_value > 0
    assert all(math.isfinite(v) and v >= 0.0 for v in res.mv_buy)
    assert all(math.isfinite(v) and v >= 0.0 for v in res.mv_sell)
    assert sum(res.goal) == pytest.approx(1.0, abs=1e-6)


def test_ev_supports_five_players_and_from_tracker():
    hand = [2, 2, 2, 2]
    tracker = BeliefTracker(seat=0, hand=hand, num_players=5, pot=200)
    obs = make_obs(seat=0, hand=hand, chips=(310,) * 5, events=[Event(1, "trade", 1, H, None, 12, 2)])
    tracker.update(obs.events)
    res = from_tracker(tracker, obs)
    assert len(res.mv_buy) == 4 and len(res.mv_sell) == 4
    assert math.isfinite(res.hand_value)
    assert all(v >= 0.0 for v in res.mv_buy) and all(v >= 0.0 for v in res.mv_sell)
