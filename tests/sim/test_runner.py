from figgie.engine.types import GameConfig
from figgie.sim.runner import run_duplicate

CFG = GameConfig(duration_s=5.0)


def test_duplicate_rotates_hands():
    recs = run_duplicate(["bayes", "market_maker", "sniper", "random"], deals=2, cfg=CFG)
    assert len(recs) == 8
    assert recs[1].initial_hands[0] == recs[0].initial_hands[1]


def test_parallel_matches_serial():
    names = ["random"] * 4
    a = run_duplicate(names, deals=2, cfg=CFG, workers=1)
    b = run_duplicate(names, deals=2, cfg=CFG, workers=2)
    assert [r.events for r in a] == [r.events for r in b]


def test_slow_agent_forces_single_worker(monkeypatch):
    import figgie.sim.runner as runner
    from figgie.agents.base import Agent
    from figgie.agents.registry import register

    @register("slow_test", slow=True)
    class SlowTest(Agent):
        pass

    def boom(*a, **k):
        raise AssertionError("不应创建进程池")

    monkeypatch.setattr(runner, "ProcessPoolExecutor", boom)
    assert len(run_duplicate(["slow_test", "random", "random", "random"], deals=1, cfg=CFG, workers=4)) == 4
