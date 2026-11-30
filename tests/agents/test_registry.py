import pytest

import figgie.agents  # noqa: F401  触发注册
from figgie.agents.registry import list_agents, make_agent


def test_builtin_agents_registered():
    names = [a["name"] for a in list_agents()]
    assert {"random", "long_suit"} <= set(names)


def test_unknown_agent_raises():
    with pytest.raises(ValueError, match="Unknown agent"):
        make_agent("nope")
