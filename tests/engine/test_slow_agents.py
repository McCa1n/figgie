import time
from concurrent.futures import ThreadPoolExecutor

from figgie.agents.base import Agent
from figgie.engine.game import Game
from figgie.engine.types import Bid, GameConfig, Suit


class Sleepy(Agent):
    measured_latency = True

    def act(self, obs):
        time.sleep(0.3)
        return [Bid(Suit.SPADES, 3)] if obs.tick == 0 else []


class Idle(Agent):
    pass


CFG = GameConfig(duration_s=2.0, tick_ms=100)


def test_batch_measured_latency_delays_action():
    g = Game([Sleepy(), Idle(), Idle(), Idle()], CFG, seed=0)
    g.run()
    assert g.market.events[0].tick >= 3


def test_live_executor_does_not_block_clock():
    with ThreadPoolExecutor(2) as ex:
        g = Game([Sleepy(), Idle(), Idle(), Idle()], CFG, seed=0, executor=ex)
        t0 = time.perf_counter()
        g.step()
        g.step()
        assert time.perf_counter() - t0 < 0.1
        while not g.market.events and not g.done:
            g.step()
            time.sleep(0.1)
        assert g.market.events and g.market.events[0].kind == "quote"
