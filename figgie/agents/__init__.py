"""所有 agent。导入本包即完成内置 bot 的注册。"""
import importlib.util

from figgie.ml.paths import goal_model_path, goal_v2_model_path, val_model_path
from figgie.rl.paths import default_model_path, lstm2_model_path, lstm_model_path

from . import bayes, ev_bot, long_suit, market_maker, random_bot, sniper  # noqa: F401
from .registry import register_lazy

# 依赖较重的 agent 懒加载：真正用到时才导入 torch / sklearn / transformers
register_lazy("gbdt", "figgie.agents.gbdt_bot", "GBDTAgent", available=lambda: goal_model_path().exists())
register_lazy("gbdt_val", "figgie.agents.gbdt_val_bot", "GBDTValAgent", available=lambda: val_model_path().exists())
register_lazy("gbdt_v2", "figgie.agents.gbdt_v2_bot", "GBDTv2Agent", available=lambda: goal_v2_model_path().exists())
register_lazy("rl_ppo", "figgie.rl.agent", "RLAgent", available=lambda: default_model_path().exists())
register_lazy("rl_lstm", "figgie.rl.lstm.agent", "LSTMAgent", available=lambda: lstm_model_path().exists())
register_lazy("rl_lstm2", "figgie.rl.lstm2.agent", "LSTM2Agent", available=lambda: lstm2_model_path().exists())
def _llm_available() -> bool:
    """装了 transformers 且权重已在本地缓存才可选，避免选中后悄悄下载 4 GB。"""
    if importlib.util.find_spec("transformers") is None:
        return False
    from figgie.llm import backend

    return backend.weights_cached()


register_lazy("qwen_llm", "figgie.llm.agent", "LLMAgent", slow=True, available=_llm_available)
