"""rl_ppo：加载 PPO 检查点上桌。"""
from __future__ import annotations

import multiprocessing
from pathlib import Path

import numpy as np
import torch

from figgie.agents.base import Agent, GameStartInfo
from figgie.engine.observation import Observation
from figgie.engine.types import Action

from .actions import ACTION_SPACE, action_mask, decode
from .features import FeatureEncoder, obs_dim
from .paths import default_model_path
from .ppo import load_policy


class RLAgent(Agent):
    name = "rl_ppo"

    def __init__(self, seed: int | None = None, model_path: str | None = None, greedy: bool = True) -> None:
        super().__init__(seed)
        if multiprocessing.parent_process() is not None:
            torch.set_num_threads(1)  # 只在批量统计的子进程里限制线程，不影响主进程（训练、服务器）
        self.net, self.meta = load_policy(Path(model_path) if model_path else default_model_path())
        if self.meta.get("action_space") != ACTION_SPACE:
            raise ValueError("rl_ppo model was trained with an older action space; retrain it with figgie.rl.train")
        self.greedy = greedy
        self.decision_ticks = int(self.meta.get("decision_ticks", 2))
        self.encoder: FeatureEncoder | None = None

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        if obs_dim(info.num_players) != self.meta["obs_dim"]:
            raise ValueError(f"rl_ppo was trained for {self.meta.get('num_players', 4)} players, "
                             f"this table has {info.num_players}")
        self.encoder = FeatureEncoder(info.num_players)
        self.encoder.reset(info)

    def belief(self) -> list[float] | None:
        return list(self.encoder.gp) if self.encoder else None

    def act(self, obs: Observation) -> list[Action]:
        assert self.encoder is not None
        x = self.encoder.encode(obs)  # 每拍都编码，保持事件增量读取
        if obs.tick % self.decision_ticks:
            return []
        mask = action_mask(obs, self.encoder.vals)
        with torch.no_grad():
            logits, _ = self.net(torch.from_numpy(x)[None])
            logits = logits[0].masked_fill(~torch.from_numpy(mask), -1e9)
        if self.greedy:
            a = int(torch.argmax(logits))
        else:
            p = torch.softmax(logits, -1).numpy().astype(np.float64)
            a = int(self.rng.choices(range(len(p)), weights=p)[0])
        return decode(a, obs, self.encoder.vals)
