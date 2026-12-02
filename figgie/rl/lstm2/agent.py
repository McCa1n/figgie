"""rl_lstm2：加载 v2 LSTM 模型上桌。"""
from __future__ import annotations

import multiprocessing
from pathlib import Path

import torch

from figgie.agents.base import Agent, GameStartInfo
from figgie.engine.observation import Observation
from figgie.engine.types import Action

from ..lstm.model import GOAL_OF_DECK, LSTMPolicy, masked_dist
from ..paths import lstm2_model_path
from .actions import action_mask, decode
from .features import Encoder2, obs_dim2

KIND = "lstm-v2"
_NET_CACHE: dict[tuple[str, int], tuple[LSTMPolicy, dict]] = {}


def load_lstm2(path: Path) -> tuple[LSTMPolicy, dict]:
    """按 (路径, 修改时间) 缓存模型，避免批量对局或联赛快照加载反复反序列化。"""
    p = Path(path)
    key = (str(p.resolve()), p.stat().st_mtime_ns)
    if key not in _NET_CACHE:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        if meta.get("kind") != KIND:
            raise ValueError(f"not an rl_lstm2 checkpoint (got kind={meta.get('kind')!r})")
        net = LSTMPolicy(meta["obs_dim"], meta["hidden"], meta["num_players"] - 1)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        _NET_CACHE[key] = (net, meta)
    return _NET_CACHE[key]


class LSTM2Agent(Agent):
    name = "rl_lstm2"

    def __init__(
        self,
        seed: int | None = None,
        model_path: str | None = None,
        greedy: bool = True,
        goal_model_path: str | None = None,
    ) -> None:
        super().__init__(seed)
        if multiprocessing.parent_process() is not None:
            torch.set_num_threads(1)
        self.net, self.meta = load_lstm2(Path(model_path) if model_path else lstm2_model_path())
        self.greedy = greedy
        self.goal_source = str(self.meta.get("goal_source", "tracker"))
        self.goal_model_path = goal_model_path
        self.decision_ticks = int(self.meta["decision_ticks"])
        self.encoder: Encoder2 | None = None
        self.state = self.net.initial_state(1)
        self._goal: list[float] | None = None

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        if obs_dim2(info.num_players) != self.meta["obs_dim"]:
            raise ValueError(
                f"rl_lstm2 was trained for {self.meta['num_players']} players, this table has {info.num_players}"
            )
        self.encoder = Encoder2(info.num_players, goal_source=self.goal_source, goal_model_path=self.goal_model_path)
        self.encoder.reset(info)
        self.state = self.net.initial_state(1)
        self._goal = self.encoder.tracker.goal_probs() if self.encoder.tracker else None

    def belief(self) -> list[float] | None:
        return self._goal

    def act(self, obs: Observation) -> list[Action]:
        if obs.tick % self.decision_ticks:
            return []
        assert self.encoder is not None
        x, ev = self.encoder.encode_with_ev(obs)
        mask = torch.from_numpy(action_mask(obs, ev.mv_buy, ev.mv_sell))[None]
        with torch.no_grad():
            logits, _, deck_logits, _, self.state = self.net.step(torch.from_numpy(x)[None], self.state)
            dist = masked_dist(logits, mask)
            subs = (logits.masked_fill(~mask, -1e9).argmax(-1) if self.greedy else dist.sample())[0]
            self._goal = (deck_logits.softmax(-1) @ GOAL_OF_DECK)[0].tolist()
        return decode(subs.tolist(), obs, ev.mv_buy, ev.mv_sell)
