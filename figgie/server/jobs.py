"""后台批量统计任务（线程 + 多进程），供网页统计页轮询进度。"""
from __future__ import annotations

import logging
import os
import random
import threading
import uuid
from dataclasses import asdict, dataclass, field

from figgie.agents.registry import get_spec
from figgie.engine.types import GameConfig
from figgie.sim.runner import run_duplicate
from figgie.sim.stats import summarize
from figgie.sim.storage import save_run

log = logging.getLogger(__name__)
MAX_DEALS = 100_000


@dataclass
class Job:
    id: str
    total: int
    status: str = "running"
    done: int = 0
    run_id: str | None = None
    stats: list[dict] | None = None
    error: str | None = None
    agents: list[str] = field(default_factory=list)


class BatchJobs:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}

    def start(self, agents: list[str], deals: int, seed: int | None = None, workers: int | None = None) -> str:
        if len(agents) not in (4, 5):
            raise ValueError("A lineup needs 4 or 5 agents")
        if not 1 <= deals <= MAX_DEALS:
            raise ValueError(f"Deals must be between 1 and {MAX_DEALS}")
        for name in agents:
            spec = get_spec(name)  # 未知名字抛 ValueError
            if not spec.available():
                raise ValueError(f"{name} is not available (RL needs a trained model; the LLM needs transformers installed)")
        cfg = GameConfig(num_players=len(agents))
        seed = random.randrange(1 << 30) if seed is None else seed
        workers = workers or max(1, (os.cpu_count() or 2) - 1)
        job = Job(id=uuid.uuid4().hex[:12], total=deals * cfg.num_players, agents=list(agents))
        self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job, agents, deals, seed, cfg, workers), daemon=True).start()
        return job.id

    def _run(self, job: Job, agents: list[str], deals: int, seed: int, cfg: GameConfig, workers: int) -> None:
        def progress(done: int, total: int) -> None:
            job.done = done

        try:
            records = run_duplicate(agents, deals, seed, cfg, workers, progress)
            stats = summarize(records)
            job.run_id = save_run(agents, records, stats, cfg, seed)
            job.stats = [asdict(s) for s in stats]
            job.status = "done"
        except Exception as e:  # 失败要让页面看到原因，而不是一直转圈
            log.exception("批量统计失败")
            job.error, job.status = str(e), "error"

    def status(self, job_id: str) -> dict:
        j = self.jobs[job_id]  # KeyError → 404
        return {"status": j.status, "done": j.done, "total": j.total, "run_id": j.run_id,
                "stats": j.stats, "error": j.error, "agents": j.agents}
