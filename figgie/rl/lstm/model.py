"""LSTM 策略网络：编码器 → LSTMCell → 策略头（4 个花色各 14 选 1）/ 价值头 / 两个辅助头。

辅助头：预测真实牌堆（12 类）和对手当前手牌（每人每花色张数），帮助网络学会"读盘面"。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from figgie.engine.deck import all_deck_configs

from .actions import N_SUB

# 12 种牌堆 → 目标花色的 one-hot（用来把牌堆预测汇总成目标花色概率）
GOAL_OF_DECK = torch.zeros(12, 4)
for _i, _d in enumerate(all_deck_configs()):
    GOAL_OF_DECK[_i, int(_d.goal)] = 1.0


def masked_dist(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    """logits/mask 形状 (..., 4, N_SUB)；被屏蔽的子动作 logits 置为 -1e9。"""
    return Categorical(logits=logits.masked_fill(~mask, -1e9))


class LSTMPolicy(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128, n_opp: int = 3) -> None:
        super().__init__()
        self.hidden, self.n_opp = hidden, n_opp
        self.enc = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, hidden), nn.Tanh())
        self.lstm = nn.LSTMCell(hidden, hidden)
        self.pi = nn.Linear(hidden, 4 * N_SUB)
        self.v = nn.Linear(hidden, 1)
        self.aux_deck = nn.Linear(hidden, 12)
        self.aux_hands = nn.Linear(hidden, n_opp * 4)

    def initial_state(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(batch, self.hidden), torch.zeros(batch, self.hidden)

    def step(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor], start: torch.Tensor | None = None):
        """一步前向。start=1 的样本先清空记忆（新一局开始）。"""
        h, c = state
        if start is not None:
            keep = (1.0 - start).unsqueeze(-1)
            h, c = h * keep, c * keep
        h, c = self.lstm(self.enc(x), (h, c))
        return (self.pi(h).view(-1, 4, N_SUB), self.v(h).squeeze(-1), self.aux_deck(h),
                self.aux_hands(h).view(-1, self.n_opp, 4), (h, c))
