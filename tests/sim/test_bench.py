import json
from pathlib import Path

from figgie.sim.bench import LINEUPS, run_bench


def test_bench_runs_and_writes_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FIGGIE_RUNS_DIR", str(tmp_path))
    res = run_bench(
        candidates=["random", "nonexistent_bot"],
        deals=2,
        seed=7,
        workers=1,
        duration_s=8.0,
        h2h=["random", "bayes", "long_suit", "market_maker"],
    )
    out = capsys.readouterr().out
    assert "skip unavailable candidate: nonexistent_bot" in out
    assert "Candidate x Lineup" in out
    assert "H2H" in out

    # 自动加入 bayes 对照组
    assert res["candidates"] == ["random", "bayes"]
    assert res["skipped"] == ["nonexistent_bot"]
    for cand in ("random", "bayes"):
        for lname, _ in LINEUPS:
            assert lname in res["matrix"][cand]
            assert "mean_pnl" in res["matrix"][cand][lname]
    assert len(res["h2h"]) == 4

    saved = Path(res["path"])
    assert saved.exists() and saved.parent == tmp_path / "bench"
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["deals"] == 2 and loaded["seed"] == 7
    assert "matrix" in loaded and "h2h" in loaded
