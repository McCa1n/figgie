"""bayes：开局手牌精确贝叶斯推断，吃掉明显错价的单，并围绕估值双边报价。"""
from __future__ import annotations

from figgie.engine.observation import Observation
from figgie.engine.types import Action

from .registry import register
from .value_base import ValueAgent


@register("bayes")
class BayesAgent(ValueAgent):
    name = "bayes"

    def __init__(self, seed: int | None = None, edge: float = 2.0, take_edge: float = 1.0, dynamic: bool = True) -> None:
        super().__init__(seed, dynamic)
        self.edge = edge            # 挂单离估值的距离
        self.take_edge = take_edge  # 吃单要求的最小优势

    def act(self, obs: Observation) -> list[Action]:
        self.refresh(obs)
        acts: list[Action] = []
        take = self.take_action(obs, self.take_edge)
        if take is not None:
            acts.append(take)  # 吃单放最前，避免被每拍动作上限截掉
        return acts + self.quote_actions(obs, self.edge)


@register("bayes_static")
class BayesStaticAgent(BayesAgent):
    """旧版 bayes：只用开局手牌，不随对局更新信念（用来对比实时信念的效果）。"""
    name = "bayes_static"

    def __init__(self, seed: int | None = None) -> None:
        super().__init__(seed, dynamic=False)
