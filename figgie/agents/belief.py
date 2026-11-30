"""贝叶斯信念：在 12 种牌堆构成上做推断。

- posterior(hand)：只用开局手牌的精确后验（静态）。
- BeliefTracker：随对局中的公开事件实时更新后验（动态），证据有三类：
  1. 开局手牌：多元超几何似然（精确）。
  2. 暴露的牌：对手卖出的、不是之前买进的牌，一定来自他的开局手牌，
     说明牌堆里该花色至少还有这么多张（硬约束），并按"从其余未知牌里抽到"
     的超几何似然加权（卖家会挑着卖，所以乘一个 <1 的权重 reveal_weight）。
  3. 报价与成交（order flow）：对手在某花色出高买价，说明他觉得它是目标；
     挂出便宜卖价，说明他觉得不是。每个对手每个花色只取"见过的最高买价 /
     最低卖价"，防止抬价刷屏被重复计算；自己的报价和成交不算证据。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from math import comb

from figgie.engine.deck import all_deck_configs
from figgie.engine.types import Event, Side, Suit

_CONFIGS = all_deck_configs()

# 证据权重：在 720 局（3 种阵容）记录上校准，按"猜中目标"的对数得分选最优。
# 结果：flow=0.05、reveal=0 最好，终局猜中率 39%（只看手牌）→ 57%。
# 把暴露牌当随机抽样（reveal>0）反而变差：卖家是挑着卖的，所以只保留"至少这么多张"的硬约束。
FLOW_WEIGHT = 0.05    # 每 1 美元报价信号的对数似然权重
REVEAL_WEIGHT = 0.0   # 暴露牌超几何似然的指数（1 = 当作随机抽样，0 = 只用硬约束）
FLOW_REF = 20.0       # 卖价低于它才算"这不是目标"的信号
FLOW_CAP = 25         # 单笔报价信号的上限


def posterior(hand: Sequence[int]) -> list[float]:
    """P(构成 | 手牌)，顺序同 all_deck_configs()。
    似然 ∝ ∏ C(n_s, h_s)（多元超几何，公共分母约掉），均匀先验。"""
    weights = []
    for d in _CONFIGS:
        w = 1
        for s in Suit:
            if hand[s] > d.counts[s]:
                w = 0
                break
            w *= comb(d.counts[s], hand[s])
        weights.append(w)
    total = sum(weights)
    if total == 0:
        return [1 / len(_CONFIGS)] * len(_CONFIGS)
    return [w / total for w in weights]


def goal_probs(post: Sequence[float]) -> list[float]:
    """按 Suit 索引的 P(该花色是目标)。"""
    out = [0.0] * 4
    for p, d in zip(post, _CONFIGS):
        out[d.goal] += p
    return out


def card_values(post: Sequence[float], pot: int = 200) -> list[float]:
    """每花色一张牌的期望价值（固定单价）：目标牌值 pot/目标张数（8 张→25，10 张→20）。"""
    out = [0.0] * 4
    for p, d in zip(post, _CONFIGS):
        out[d.goal] += p * pot / d.counts[d.goal]
    return out


def _log_comb(n: int, k: int) -> float:
    return math.log(comb(n, k)) if 0 <= k <= n else -math.inf


class BeliefTracker:
    """某个席位的实时信念。每拍把 obs.events 传给 update()，它只处理新事件。"""

    def __init__(self, seat: int, hand: Sequence[int], num_players: int, pot: int = 200,
                 flow_weight: float | None = None, reveal_weight: float | None = None) -> None:
        self.seat = seat
        self.hand = tuple(hand)
        self.n = num_players
        self.pot = pot
        self.flow_weight = FLOW_WEIGHT if flow_weight is None else flow_weight
        self.reveal_weight = REVEAL_WEIGHT if reveal_weight is None else reveal_weight
        self.known = [[0] * 4 for _ in range(num_players)]       # 对手手里已知的牌（买进的）
        self.revealed = [0] * 4                                   # 对手开局手牌里被卖出而暴露的牌
        self.best_bid = [[0] * 4 for _ in range(num_players)]     # 每个对手每个花色见过的最高买价
        self.best_offer: list[list[int | None]] = [[None] * 4 for _ in range(num_players)]
        self._seen = 0
        self._hand_logw = [sum(_log_comb(d.counts[s], self.hand[s]) for s in Suit) for d in _CONFIGS]
        self._post = posterior(self.hand)

    # ---- 证据 ----
    def flow_scores(self) -> list[float]:
        """每个花色"是目标"的报价信号（美元）：高买价加分，便宜卖价减分。"""
        out = [0.0] * 4
        for p in range(self.n):
            if p == self.seat:
                continue
            for s in Suit:
                out[s] += min(self.best_bid[p][s], FLOW_CAP)
                off = self.best_offer[p][s]
                if off is not None:
                    out[s] -= max(0.0, FLOW_REF - off)
        return out

    def _ingest(self, e: Event) -> bool:
        me = self.seat
        if e.kind == "quote" and e.player != me and e.suit is not None:
            p, s = e.player, e.suit
            if e.side == Side.BID and e.price > self.best_bid[p][s]:
                self.best_bid[p][s] = e.price
                return True
            if e.side == Side.OFFER and (self.best_offer[p][s] is None or e.price < self.best_offer[p][s]):
                self.best_offer[p][s] = e.price
                return True
            return False
        if e.kind != "trade" or e.suit is None:
            return False
        s, buyer, seller, changed = e.suit, e.player, e.other, False
        if seller != me:
            if self.known[seller][s] > 0:
                self.known[seller][s] -= 1        # 转卖之前买进的牌，不是新证据
            else:
                self.revealed[s] += 1             # 来自他的开局手牌
                changed = True
            off = self.best_offer[seller][s]
            if off is None or e.price < off:
                self.best_offer[seller][s] = e.price
                changed = True
        if buyer != me:
            self.known[buyer][s] += 1
            if e.price > self.best_bid[buyer][s]:
                self.best_bid[buyer][s] = e.price
                changed = True
        return changed

    def update(self, events: Sequence[Event]) -> bool:
        """处理新事件；后验有变化时返回 True。"""
        changed = False
        for e in events[self._seen:]:
            changed |= self._ingest(e)
        self._seen = len(events)
        if changed:
            self._recompute()
        return changed

    def _recompute(self) -> None:
        flow = self.flow_scores()
        logw = []
        for d, base in zip(_CONFIGS, self._hand_logw):
            rest = [d.counts[s] - self.hand[s] for s in Suit]
            if base == -math.inf or any(self.revealed[s] > rest[s] for s in Suit):
                logw.append(-math.inf)
                continue
            reveal = sum(_log_comb(rest[s], self.revealed[s]) for s in Suit)
            logw.append(base + self.reveal_weight * reveal + self.flow_weight * flow[d.goal])
        top = max(logw)
        if top == -math.inf:  # 证据自相矛盾（理论上不会发生）：退回只用手牌
            self._post = posterior(self.hand)
            return
        w = [math.exp(x - top) for x in logw]
        total = sum(w)
        self._post = [x / total for x in w]

    # ---- 结果 ----
    def posterior(self) -> list[float]:
        return list(self._post)

    def goal_probs(self) -> list[float]:
        return goal_probs(self._post)

    def card_values(self) -> list[float]:
        return card_values(self._post, self.pot)
