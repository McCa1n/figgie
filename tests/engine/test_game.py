import dataclasses

import pytest

from figgie.agents.base import Agent
from figgie.engine.deck import DeckConfig
from figgie.engine.game import Game
from figgie.engine.latency import LatencyPolicy
from figgie.engine.observation import Observation
from figgie.engine.types import Bid, GameConfig, Offer, Suit

S, C, H, D = Suit
FAST = GameConfig(duration_s=1.0)  # 4 拍
HANDS = (DeckConfig(S, C), [[3, 5, 1, 1], [4, 2, 2, 2], [3, 1, 3, 3], [2, 0, 4, 4]])


class Scripted(Agent):
    def __init__(self, script=None):
        super().__init__()
        self.script, self.calls = script or {}, []

    def act(self, obs):
        self.calls.append(obs.tick)
        return self.script.get(obs.tick, [])


class Noisy(Agent):
    def act(self, obs):
        if self.rng.random() < 0.3:
            s = Suit(self.rng.randrange(4))
            p = self.rng.randint(1, 20)
            return [Offer(s, p)] if obs.hand[s] and self.rng.random() < 0.5 else [Bid(s, p)]
        return []


def test_runs_to_end_and_conserves_chips():
    g = Game([Scripted() for _ in range(4)], FAST, seed=1)
    rec = g.run()
    assert g.tick == 4 and g.done and sum(rec.settlement.final_chips) == pytest.approx(1400)


def test_all_seats_decide_on_same_snapshot():
    a = [Scripted({0: [Bid(S, 5)]}), Scripted({0: [Bid(S, 5)]}), Scripted(), Scripted()]
    g = Game(a, FAST, seed=3, deal_override=HANDS)
    g.step()
    assert sum(e.kind == "quote" for e in g.market.events) == 1
    assert sorted(len(r) for r in g.rejections[:2]) == [0, 1]


def test_latency_delays_execution_and_blocks_new_decisions():
    a0 = Scripted({0: [Bid(S, 5)]})
    g = Game([a0, Scripted(), Scripted(), Scripted()], GameConfig(duration_s=2.0), seed=0,
             latency=LatencyPolicy(seconds=[0.5, 0, 0, 0], jitter=0.0), deal_override=HANDS)
    g.run()
    assert g.market.events[0].tick == 2 and a0.calls[:2] == [0, 3]


def test_same_seed_same_game():
    def run():
        return Game([Noisy(seed=i) for i in range(4)], seed=9).run().events

    assert run() == run()


def test_rotation_rotates_hands():
    g = Game([Scripted() for _ in range(4)], FAST, seed=5, rotation=1, deal_override=HANDS)
    assert list(g.observe(0).hand) == HANDS[1][1]


def test_observation_fields_exact_and_private():
    assert {f.name for f in dataclasses.fields(Observation)} == {
        "seat", "tick", "num_ticks", "tick_ms", "hand", "chips", "card_counts",
        "bids", "offers", "events", "rejections"}
    g = Game([Scripted() for _ in range(4)], FAST, seed=2, deal_override=HANDS)
    assert list(g.observe(2).hand) == HANDS[1][2] and g.observe(2).card_counts == (10, 10, 10, 10)


def test_public_state_hides_hands_unless_reveal():
    g = Game([Scripted() for _ in range(4)], FAST, seed=2, deal_override=HANDS)
    ps = g.public_state(viewer=0, reveal=False)
    assert ps["hands"][0] == HANDS[1][0] and ps["hands"][1] is None
    assert set(ps["book"]) == {"S", "C", "H", "D"}
    assert all(h is not None for h in g.public_state(viewer=None, reveal=True)["hands"])


def test_misbehaving_agents_do_not_break_game():
    class Boom(Agent):
        def act(self, obs):
            raise RuntimeError("boom")

    junk = Scripted({0: ["junk", 42, Bid(S, 5)]})
    spam = Scripted({0: [Bid(H, p) for p in range(1, 21)]})
    g = Game([Boom(), junk, spam, Scripted()], FAST, seed=4, deal_override=HANDS)
    g.step()
    assert g.market.bids[S].price == 5 and g.market.bids[H].price == 8
    g.run()
    assert g.done


def test_junk_field_values_are_rejected_not_crash():
    import numpy as np

    from figgie.engine.types import Cancel, Side
    from figgie.sim.storage import record_to_json

    junk = Scripted({0: [Bid(7, 5), Bid("H", 5), Cancel(9, Side.BID), Offer(-1, 5),
                         Bid(S, True), Bid(S, np.int64(5))],
                     1: [Cancel(S, "bid")]})
    g = Game([junk, Scripted(), Scripted(), Scripted()], FAST, seed=4, deal_override=HANDS)
    rec = g.run()
    assert g.done and g.market.bids[S] is None  # np.int64 价格被接受后又被 Cancel(S,"bid") 撤掉
    assert sum(r[2] == "bad_action" for r in g.rejections[0]) == 5
    assert any(e.kind == "cancel" and e.side is Side.BID for e in rec.events)
    record_to_json(rec)  # 不再因为字符串 side 失败


def test_record_counts_errors_and_rejections():
    class Boom(Agent):
        def act(self, obs):
            raise RuntimeError("boom")

    g = Game([Boom(), Scripted({0: [Bid(S, 0)]}), Scripted(), Scripted()], FAST, seed=4, deal_override=HANDS)
    rec = g.run()
    assert rec.agent_stats[0]["errors"] == 4 and rec.agent_stats[1]["rejections"] == 1
