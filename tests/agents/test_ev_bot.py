from figgie.agents.registry import make_agent
from figgie.engine.game import Game
from figgie.engine.types import GameConfig


def test_ev_bot_plays_full_game_cleanly():
    names = ["ev_bot", "bayes", "long_suit", "random"]
    agents = [make_agent(n, seed=i) for i, n in enumerate(names)]
    rec = Game(agents, GameConfig(), seed=42, names=names).run()
    assert rec.beliefs[0] is not None and abs(sum(rec.beliefs[0]) - 1.0) < 1e-6
    assert rec.agent_stats[0]["errors"] == 0
    assert rec.agent_stats[0]["rejections"] < 200
