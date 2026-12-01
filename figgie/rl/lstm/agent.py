"""rl_lstm：加载 v3 LSTM 模型上桌。belief() 返回辅助头读出的目标花色概率。"""
from __future__ import annotations

import multiprocessing
from pathlib import Path

import torch

from figgie.agents.base import Agent, GameStartInfo
from figgie.engine.observation import Observation
from figgie.engine.types import Action

from ..paths import lstm_model_path
from .actions import action_mask, decode
from .features import Encoder, obs_dim
from .model import GOAL_OF_DECK, masked_dist
from .ppo import load


class LSTMAgent(Agent):
    name = "rl_lstm"

    def __init__(self, seed: int | None = None, model_path: str | None = None, greedy: bool = True) -> None:
        super().__init__(seed)
        if multiprocessing.parent_process() is not None:
            torch.set_num_threads(1)  # 批量统计的子进程里限制线程，避免 14 个进程互相抢 CPU
        self.net, self.meta = load(Path(model_path) if model_path else lstm_model_path())
        self.greedy = greedy
        self.decision_ticks = int(self.meta["decision_ticks"])
        self.encoder: Encoder | None = None
        self.state = self.net.initial_state(1)
        self._goal: list[float] | None = None

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        if obs_dim(info.num_players) != self.meta["obs_dim"]:
            raise ValueError(f"rl_lstm was trained for {self.meta['num_players']} players, "
                             f"this table has {info.num_players}")
        self.encoder = Encoder(info.num_players)
        self.encoder.reset(info)
        self.state = self.net.initial_state(1)  # 每局清空记忆
        self._goal = self.encoder.tracker.goal_probs() if self.encoder.tracker else None

    def belief(self) -> list[float] | None:
        return self._goal

    def act(self, obs: Observation) -> list[Action]:
        if obs.tick % self.decision_ticks:
            return []
        assert self.encoder is not None and self.encoder.tracker is not None
        x = self.encoder.encode(obs)
        values = self.encoder.tracker.card_values()
        mask = torch.from_numpy(action_mask(obs, values))[None]
        with torch.no_grad():
            logits, _, deck_logits, _, self.state = self.net.step(torch.from_numpy(x)[None], self.state)
            dist = masked_dist(logits, mask)
            subs = (logits.masked_fill(~mask, -1e9).argmax(-1) if self.greedy else dist.sample())[0]
            self._goal = (deck_logits.softmax(-1) @ GOAL_OF_DECK)[0].tolist()
        return decode(subs.tolist(), obs, values)
