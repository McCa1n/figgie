"""所有 agent。导入本包即完成内置 bot 的注册。"""
import importlib.util

from figgie.rl.paths import default_model_path

from . import bayes, long_suit, market_maker, random_bot, sniper  # noqa: F401
from .registry import register_lazy

# 依赖较重的 agent 懒加载：真正用到时才导入 torch / transformers
register_lazy("rl_ppo", "figgie.rl.agent", "RLAgent", available=lambda: default_model_path().exists())
register_lazy("qwen_llm", "figgie.llm.agent", "LLMAgent", slow=True,
              available=lambda: importlib.util.find_spec("transformers") is not None)
