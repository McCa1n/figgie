from figgie.engine.types import GameConfig
from figgie.sim import storage
from figgie.sim.runner import play_game, run_duplicate
from figgie.sim.stats import summarize

CFG = GameConfig(duration_s=5.0)


def test_record_round_trip():
    r = play_game(["bayes", "market_maker", "sniper", "random"], seed=3, cfg=CFG)
    assert storage.record_from_json(storage.record_to_json(r)) == r


def test_save_and_load_run(tmp_path, monkeypatch):
    monkeypatch.setenv("FIGGIE_RUNS_DIR", str(tmp_path))
    names = ["random"] * 4
    recs = run_duplicate(names, deals=1, cfg=CFG)
    run_id = storage.save_run(names, recs, summarize(recs), CFG, seed=0)
    assert storage.list_runs()[0]["run_id"] == run_id
    assert storage.load_game(run_id, 0) == recs[0]
    assert len(storage.load_summary(run_id)["stats"]) == 4
