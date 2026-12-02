"""模型路径（不导入 torch，注册表可以放心引用）。"""
from __future__ import annotations

import os
from pathlib import Path


def default_model_path() -> Path:
    return Path(os.environ.get("FIGGIE_RL_MODEL", "models/rl/ppo.pt"))


def lstm_model_path() -> Path:
    return Path(os.environ.get("FIGGIE_LSTM_MODEL", "models/rl/lstm.pt"))


def lstm2_model_path() -> Path:
    return Path(os.environ.get("FIGGIE_LSTM2_MODEL", "models/rl/lstm2.pt"))
