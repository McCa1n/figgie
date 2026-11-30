import time

from fastapi.testclient import TestClient

from figgie.agents.base import Agent
from figgie.agents.registry import register
from figgie.server.app import create_app


def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FIGGIE_RUNS_DIR", str(tmp_path))
    return TestClient(create_app())


def wait_job(c, job):
    for _ in range(300):
        st = c.get(f"/api/batch/{job}").json()
        if st["status"] != "running":
            return st
        time.sleep(0.1)
    raise AssertionError("batch job timed out")


def test_batch_small_run_completes(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    job = c.post("/api/batch", json={"agents": ["random"] * 4, "deals": 2, "seed": 1}).json()["job_id"]
    st = wait_job(c, job)
    assert st["status"] == "done" and len(st["stats"]) == 4
    assert c.get("/api/runs").json()[0]["run_id"] == st["run_id"]
    assert c.get(f"/api/runs/{st['run_id']}").json()["games"] == 8
    assert c.get(f"/api/runs/{st['run_id']}/games/0").status_code == 200


def test_batch_rejects_unknown_agent(tmp_path, monkeypatch):
    r = client(tmp_path, monkeypatch).post("/api/batch", json={"agents": ["nope"] * 4, "deals": 1})
    assert r.status_code == 400 and "nope" in r.json()["detail"]


def test_batch_rejects_unavailable_agent(tmp_path, monkeypatch):
    @register("ghost_test", available=lambda: False)
    class Ghost(Agent):
        pass

    r = client(tmp_path, monkeypatch).post(
        "/api/batch", json={"agents": ["ghost_test", "random", "random", "random"], "deals": 1})
    assert r.status_code == 400 and "ghost_test" in r.json()["detail"]


def test_unknown_run_is_404(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    assert c.get("/api/runs/nope").status_code == 404
    assert c.get("/api/runs/..%2F..%2Fetc").status_code == 404


def test_live_history_empty(tmp_path, monkeypatch):
    assert client(tmp_path, monkeypatch).get("/api/live/history").json()["games"] == 0


def test_replay_frames_endpoints(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    job = c.post("/api/batch", json={"agents": ["random"] * 4, "deals": 1, "seed": 3}).json()["job_id"]
    st = wait_job(c, job)
    r = c.get(f"/api/runs/{st['run_id']}/games/0/frames")
    assert r.status_code == 200 and len(r.json()["frames"]) > 1
    assert c.get("/api/live/games/nope/frames").status_code == 404
