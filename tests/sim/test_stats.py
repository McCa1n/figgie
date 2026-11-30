import pytest

from figgie.sim.stats import summarize
from tests.helpers import fake_record


def test_summarize_known_values():
    st = summarize([fake_record(0, [10, -10, 0, 0]), fake_record(1, [30, -30, 0, 0])])
    a = st[0]
    assert (a.label, a.games, a.mean_pnl) == ("a", 2, pytest.approx(20))
    assert (a.ci_low, a.ci_high) == (pytest.approx(0.4, abs=0.01), pytest.approx(39.6, abs=0.01))
    assert a.win_rate == 1.0 and a.goal_share == pytest.approx(0.25)


def test_duplicate_names_get_suffix():
    r = fake_record(0, [1, -1, 0, 0])
    r.names = ["bayes", "bayes", "x", "y"]
    assert [s.label for s in summarize([r])][:2] == ["bayes", "bayes#2"]
