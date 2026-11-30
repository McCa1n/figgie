import pytest

from figgie.sim.stats import summarize
from tests.helpers import fake_record


def test_summarize_known_values():
    st = summarize([fake_record(0, [10, -10, 0, 0]), fake_record(1, [30, -30, 0, 0])])
    a = st[0]
    assert (a.label, a.games, a.mean_pnl) == ("a", 2, pytest.approx(20))
    # 2 副牌 → df=1，t=12.706：半宽 = 12.706 × 14.142 / √2 = 127.06
    assert (a.ci_low, a.ci_high) == (pytest.approx(-107.06, abs=0.01), pytest.approx(147.06, abs=0.01))
    assert a.win_rate == 1.0 and a.goal_share == pytest.approx(0.25)


def test_duplicate_names_get_suffix():
    r = fake_record(0, [1, -1, 0, 0])
    r.names = ["bayes", "bayes", "x", "y"]
    assert [s.label for s in summarize([r])][:2] == ["bayes", "bayes#2"]


def test_single_deal_has_no_interval():
    a = summarize([fake_record(0, [10, -10, 0, 0])])[0]
    assert a.ci_low is None and a.ci_high is None


def test_counters_are_averaged_per_game():
    r1, r2 = fake_record(0, [1, -1, 0, 0]), fake_record(1, [1, -1, 0, 0])
    r1.agent_stats = [{"errors": 2, "rejections": 4, "calls": 10, "parse_failures": 3}] + [{}] * 3
    r2.agent_stats = [{"errors": 0, "rejections": 2, "calls": 10, "parse_failures": 1}] + [{}] * 3
    a = summarize([r1, r2])[0]
    assert a.counters == {"errors": 1.0, "rejections": 3.0, "calls": 10.0, "parse_failures": 2.0}
