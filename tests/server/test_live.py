import time

from fastapi.testclient import TestClient

from figgie.server.app import create_app


def recv_until(ws, kind, limit=500):
    for _ in range(limit):
        m = ws.receive_json()
        if m["type"] == kind:
            return m
    raise AssertionError(kind)


def test_agents_endpoint():
    names = [a["name"] for a in TestClient(create_app()).get("/api/agents").json()]
    assert "bayes" in names


def test_spectate_game_streams_and_ends(tmp_path, monkeypatch):
    monkeypatch.setenv("FIGGIE_RUNS_DIR", str(tmp_path))
    with TestClient(create_app()).websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "start", "opponents": ["random"] * 4, "human": False,
                      "speed": "instant", "duration_s": 0.5, "tick_ms": 50})
        assert recv_until(ws, "state")["tick"] >= 0
        end = recv_until(ws, "end")
        assert len(end["result"]["pnl"]) == 4 and abs(sum(end["result"]["pnl"])) < 1e-6


def test_human_rejection_has_message(tmp_path, monkeypatch):
    monkeypatch.setenv("FIGGIE_RUNS_DIR", str(tmp_path))
    with TestClient(create_app()).websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "start", "opponents": ["random"] * 3, "human": True,
                      "speed": "instant", "duration_s": 2, "tick_ms": 50})
        recv_until(ws, "state")
        ws.send_json({"type": "action", "action": {"kind": "bid", "suit": "S", "price": 0}})
        m = recv_until(ws, "rejected")
        assert m["reason"] == "bad_price" and m["message"]


def test_disconnect_stops_table():
    app = create_app()
    with TestClient(app).websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "start", "opponents": ["random"] * 4, "human": False,
                      "speed": "instant", "duration_s": 60, "tick_ms": 50})
        recv_until(ws, "state")
    deadline = time.time() + 2
    while app.state.live.running_count() and time.time() < deadline:
        time.sleep(0.05)
    assert app.state.live.running_count() == 0


def test_second_start_replaces_first():
    app = create_app()
    with TestClient(app).websocket_connect("/ws/live") as ws:
        start = {"type": "start", "opponents": ["random"] * 4, "human": False,
                 "speed": "instant", "duration_s": 60, "tick_ms": 50}
        ws.send_json(start)
        recv_until(ws, "state")
        ws.send_json(start)
        recv_until(ws, "state")
        assert app.state.live.running_count() == 1


def test_pause_freezes_clock():
    with TestClient(create_app()).websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "start", "opponents": ["random"] * 4, "human": False,
                      "speed": "instant", "duration_s": 10, "tick_ms": 50})
        recv_until(ws, "state")
        ws.send_json({"type": "pause"})
        paused = recv_until(ws, "state")  # 暂停后可能仍收到一帧
        while not paused.get("paused"):
            paused = recv_until(ws, "state")
        time.sleep(0.3)
        ws.send_json({"type": "resume"})
        nxt = recv_until(ws, "state")
        while nxt.get("paused"):
            nxt = recv_until(ws, "state")
        assert nxt["tick"] <= paused["tick"] + 2  # 没有补跑暂停期间的 6 拍


def test_closing_other_tab_keeps_my_game():
    app = create_app()
    client = TestClient(app)
    start = {"type": "start", "opponents": ["random"] * 4, "human": False,
             "speed": "instant", "duration_s": 60, "tick_ms": 50}
    with client.websocket_connect("/ws/live") as b:
        with client.websocket_connect("/ws/live") as a:
            a.send_json(start)
            recv_until(a, "state")
            b.send_json(start)
            recv_until(b, "state")
            assert "another tab" in recv_until(a, "error")["message"]
        time.sleep(0.3)
        assert app.state.live.running_count() == 1
        assert recv_until(b, "state")["tick"] >= 0
