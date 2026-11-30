from figgie.agents.registry import list_agents, make_agent
from figgie.engine.game import Game
from figgie.engine.types import GameConfig
from figgie.llm.agent import LLMAgent
from figgie.llm.backend import FakeBackend
from figgie.llm.prompt import build_messages
from tests.helpers import make_obs


def test_prompt_has_state_but_no_hidden_info():
    text = build_messages(make_obs(hand=(6, 1, 2, 1)), ["a", "b", "c", "d"])[-1]["content"]
    assert "S:6 C:1 H:2 D:1" in text
    assert "deck" not in text.lower() and "p(goal)" not in text.lower()
    hinted = build_messages(make_obs(hand=(6, 1, 2, 1)), ["a", "b", "c", "d"], hint=[0.1, 0.6, 0.2, 0.1])
    assert "p(goal)" in hinted[-1]["content"].lower()


def test_llm_agent_plays_full_game_with_fake_backend():
    fake = FakeBackend(['{"actions":[{"type":"bid","suit":"C","price":4}]}', "nonsense"])
    a = LLMAgent(backend=fake)
    g = Game([a] + [make_agent("bayes", seed=i) for i in range(3)], GameConfig(duration_s=10.0), seed=0)
    g.run()
    st = a.stats()
    assert st["calls"] > 0 and st["parse_failures"] > 0


def test_qwen_registered_as_slow():
    spec = {a["name"]: a for a in list_agents()}["qwen_llm"]
    assert spec["slow"] is True


def test_qwen_unavailable_until_weights_cached(monkeypatch):
    import figgie.llm.backend as backend

    monkeypatch.setattr(backend, "weights_cached", lambda name=backend.DEFAULT_MODEL: False)
    spec = {a["name"]: a for a in list_agents()}["qwen_llm"]
    assert spec["available"] is False


def test_generation_lock_is_shared():
    from figgie.llm.backend import TransformersBackend

    assert TransformersBackend()._gen_lock is TransformersBackend()._gen_lock
