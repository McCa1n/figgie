"""FastAPI 应用：静态页面、REST 接口、实时对局 WebSocket。"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from figgie.agents.registry import list_agents
from figgie.sim import storage
from figgie.sim.replay import replay_frames

from .jobs import BatchJobs
from .live import LiveManager


class BatchRequest(BaseModel):
    agents: list[str]
    deals: int = 200
    seed: int | None = None

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


def create_app() -> FastAPI:
    app = FastAPI(title="Figgie")
    app.state.live = LiveManager()
    app.state.jobs = BatchJobs()

    @app.get("/", include_in_schema=False)
    def index():
        page = WEB_DIR / "index.html"
        if page.exists():
            return FileResponse(page)
        return HTMLResponse("<h1>Figgie</h1><p>web/index.html is missing</p>")

    app.mount("/static", StaticFiles(directory=WEB_DIR, check_dir=False), name="static")

    @app.get("/api/agents")
    def agents() -> list[dict]:
        return list_agents()

    # ---- 批量统计 ----
    @app.post("/api/batch")
    def start_batch(req: BatchRequest) -> dict:
        try:
            return {"job_id": app.state.jobs.start(req.agents, req.deals, req.seed)}
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/batch/{job_id}")
    def batch_status(job_id: str) -> dict:
        try:
            return app.state.jobs.status(job_id)
        except KeyError as e:
            raise HTTPException(404, "Job not found") from e

    # ---- 历史记录 ----
    @app.get("/api/runs")
    def runs() -> list[dict]:
        return storage.list_runs()

    @app.get("/api/runs/{run_id}")
    def run_summary(run_id: str) -> dict:
        try:
            return storage.load_summary(run_id)
        except (FileNotFoundError, OSError) as e:
            raise HTTPException(404, "Run not found") from e

    @app.get("/api/runs/{run_id}/games/{index}")
    def run_game(run_id: str, index: int) -> dict:
        try:
            return storage.record_to_json(storage.load_game(run_id, index))
        except (FileNotFoundError, IndexError, OSError) as e:
            raise HTTPException(404, "Game not found") from e

    @app.get("/api/runs/{run_id}/games/{index}/frames")
    def run_game_frames(run_id: str, index: int) -> dict:
        try:
            return {"frames": replay_frames(storage.load_game(run_id, index)), "human_seat": None}
        except (FileNotFoundError, IndexError, OSError) as e:
            raise HTTPException(404, "Game not found") from e

    @app.get("/api/live/games/{game_id}/frames")
    def live_game_frames(game_id: str) -> dict:
        try:
            record, seat = storage.load_live_game(game_id)
        except (FileNotFoundError, OSError) as e:
            raise HTTPException(404, "Game not found") from e
        return {"frames": replay_frames(record), "human_seat": seat}

    @app.get("/api/live/history")
    def my_history() -> dict:
        return storage.live_history()

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket) -> None:
        await ws.accept()
        live: LiveManager = app.state.live
        owner = object()  # 代表这条连接

        async def send(msg: dict) -> None:
            await ws.send_json(msg)

        try:
            while True:
                msg = await ws.receive_json()
                kind = msg.get("type")
                table = live.controls(owner)
                try:
                    if kind == "start":
                        await live.start(msg, send, owner)
                    elif table is None:
                        await send({"type": "error", "message": "No game is running in this tab"})
                    elif kind == "action":
                        table.submit(msg.get("action") or {})
                    elif kind == "pause":
                        table.pause()
                    elif kind == "resume":
                        table.resume()
                    elif kind == "reveal":
                        table.reveal = bool(msg.get("on"))
                    elif kind == "stop":
                        await live.stop(owner)
                except Exception as e:  # 任何坏输入都回一条错误，而不是断开连接
                    await send({"type": "error", "message": str(e)})
        except WebSocketDisconnect:
            pass
        finally:
            await live.stop(owner)

    return app
