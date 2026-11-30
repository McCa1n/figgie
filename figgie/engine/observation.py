"""每个席位的私有观测。agent 只能拿到它，拿不到引擎对象。"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .market import Market
from .types import Action, Event, GameConfig, Quote


@dataclass(frozen=True)
class Observation:
    seat: int
    tick: int
    num_ticks: int
    tick_ms: int
    hand: tuple[int, ...]               # 自己每个花色的张数
    chips: tuple[int, ...]              # 所有玩家现金（可由公开成交推出）
    card_counts: tuple[int, ...]        # 所有玩家手牌张数（可由公开成交推出）
    bids: tuple[Quote | None, ...]      # 按 Suit 索引的最优买价
    offers: tuple[Quote | None, ...]    # 按 Suit 索引的最优卖价
    events: Sequence[Event]             # 全部公开事件（只读，勿修改）
    rejections: Sequence[tuple[int, Action, str]]  # 自己被拒的动作 (拍, 动作, 原因)（只读）

    @property
    def time_left_s(self) -> float:
        return (self.num_ticks - self.tick) * self.tick_ms / 1000.0


def build_observation(market: Market, seat: int, tick: int, cfg: GameConfig,
                      rejections: Sequence[tuple[int, Action, str]]) -> Observation:
    return Observation(
        seat=seat,
        tick=tick,
        num_ticks=cfg.num_ticks,
        tick_ms=cfg.tick_ms,
        hand=tuple(market.hands[seat]),
        chips=tuple(market.chips),
        card_counts=tuple(sum(h) for h in market.hands),
        bids=tuple(market.bids),
        offers=tuple(market.offers),
        events=market.events,
        rejections=rejections,
    )
