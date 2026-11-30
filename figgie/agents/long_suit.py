"""long_suit：认为自己最长的花色是 12 张花色，追买其同色花色，其余卖掉。"""
from __future__ import annotations

from figgie.engine.observation import Observation
from figgie.engine.types import Action, Bid, Offer, Suit, same_color

from .base import Agent, GameStartInfo
from .registry import register


@register("long_suit")
class LongSuitAgent(Agent):
    name = "long_suit"

    def __init__(self, seed: int | None = None, start_bid: int = 5, max_bid: int = 18,
                 offer_start: int = 12, offer_end: int = 2) -> None:
        super().__init__(seed)
        self.start_bid, self.max_bid = start_bid, max_bid
        self.offer_start, self.offer_end = offer_start, offer_end
        self.target = Suit.CLUBS

    def on_game_start(self, info: GameStartInfo) -> None:
        super().on_game_start(info)
        top = max(info.hand)
        longest = self.rng.choice([s for s in Suit if info.hand[s] == top])
        self.target = same_color(longest)

    def act(self, obs: Observation) -> list[Action]:
        me, acts = obs.seat, []
        # 目标花色：便宜的直接吃，否则逐步抬高买价
        s = self.target
        bid, off = obs.bids[s], obs.offers[s]
        if bid is None or bid.player != me:
            price = self.start_bid if bid is None else bid.price + 1
            if off is not None and off.player != me and off.price <= self.max_bid:
                acts.append(Bid(s, off.price, ioc=True))
            elif price <= self.max_bid:
                acts.append(Bid(s, price))
        # 其它花色：卖价随时间从 offer_start 线性降到 offer_end
        frac = obs.tick / max(1, obs.num_ticks)
        ask = max(1, round(self.offer_start - (self.offer_start - self.offer_end) * frac))
        for s in Suit:
            if s == self.target or obs.hand[s] == 0:
                continue
            bid, off = obs.bids[s], obs.offers[s]
            if bid is not None and bid.player != me and bid.price >= ask:
                acts.append(Offer(s, bid.price, ioc=True))
            elif (off is None or ask < off.price) and not (off is not None and off.player == me):
                if bid is None or ask > bid.price:
                    acts.append(Offer(s, ask))
        return acts
