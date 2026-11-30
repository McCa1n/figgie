import random

from figgie.agents.base import Agent
from figgie.engine.latency import LatencyPolicy, live_latency


def test_instant_is_zero_or_one_tick():
    p, rng = LatencyPolicy(seconds=[0.0] * 4), random.Random(0)
    assert {p.sample(0, rng) for _ in range(1000)} == {0, 1}


def test_jitter_range_one_second():
    p, rng = LatencyPolicy(seconds=[1.0] * 4), random.Random(0)
    assert {p.sample(1, rng) for _ in range(1000)} <= {3, 4, 5}


def test_human_seat_has_no_delay():
    p = LatencyPolicy(seconds=[2.0] * 4, human_seats=frozenset({0}))
    assert p.sample(0, random.Random(0)) == 0


def test_agent_override_beats_preset():
    class Slow(Agent):
        reaction_s = 2.0

    p = live_latency("instant", [Agent(), Slow(), Agent(), Agent()], human_seat=0, tick_ms=250)
    assert p.seconds[1] == 2.0 and p.seconds[2] == 0.0 and 0 in p.human_seats
