"""HumanAgent：网页上的操作通过队列交给引擎。"""
from __future__ import annotations

import threading
from collections import deque

from figgie.engine.observation import Observation
from figgie.engine.types import Action

from .base import Agent


class HumanAgent(Agent):
    name = "You"

    def __init__(self, seed: int | None = None, max_per_tick: int = 8) -> None:
        super().__init__(seed)
        self._queue: deque[Action] = deque()
        self._lock = threading.Lock()
        self.max_per_tick = max_per_tick

    def submit(self, action: Action) -> None:
        with self._lock:
            self._queue.append(action)

    def act(self, obs: Observation) -> list[Action]:
        with self._lock:
            n = min(self.max_per_tick, len(self._queue))
            return [self._queue.popleft() for _ in range(n)]
