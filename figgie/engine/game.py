"""节拍循环：一套引擎，实时和批量共用。"""
from __future__ import annotations

import copy
import logging
import math
import operator
import random
import time
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field

from figgie.agents.base import Agent, GameResult, GameStartInfo

from .deck import DeckConfig, deal
from .latency import LatencyPolicy
from .market import Market
from .observation import Observation, build_observation
from .settle import Settlement, settle
from .types import (
    ACTION_TYPES, SUIT_CODE, Action, Bid, Cancel, CancelAll, Event, GameConfig, Offer, Quote, Side, Suit,
)

log = logging.getLogger(__name__)
RECENT_TRADES = 30


@dataclass
class GameRecord:
    seed: int
    rotation: int
    cfg: GameConfig
    names: list[str]
    deck: DeckConfig
    initial_hands: list[list[int]]   # 按席位（已应用 rotation）
    final_hands: list[list[int]]
    events: list[Event]
    settlement: Settlement
    beliefs: list[list[float] | None]
    agent_stats: list[dict] = field(default_factory=list)  # 每席位计数：errors/rejections/agent 自报指标


def normalize_action(a: object) -> Action | None:
    """把 bot 返回的动作字段规范化（花色、方向、整数价格）；字段非法返回 None。"""
    try:
        if isinstance(a, (Bid, Offer)):
            if isinstance(a.price, bool) or isinstance(a.suit, bool):
                return None
            return type(a)(Suit(operator.index(a.suit)), operator.index(a.price), bool(a.ioc))
        if isinstance(a, Cancel):
            if isinstance(a.suit, bool):
                return None
            return Cancel(Suit(operator.index(a.suit)), Side(a.side))
        if isinstance(a, CancelAll):
            return a
    except (TypeError, ValueError):
        return None
    return None


def _quote_json(q: Quote | None) -> dict | None:
    return None if q is None else {"player": q.player, "price": q.price}


class Game:
    def __init__(
        self,
        agents: list[Agent],
        cfg: GameConfig = GameConfig(),
        seed: int = 0,
        latency: LatencyPolicy | None = None,
        rotation: int = 0,
        names: list[str] | None = None,
        deal_override: tuple[DeckConfig, list[list[int]]] | None = None,
        executor: Executor | None = None,
    ) -> None:
        n = cfg.num_players
        if len(agents) != n:
            raise ValueError(f"需要 {n} 个 agent，收到 {len(agents)} 个")
        self.agents = agents
        self.cfg = cfg
        self.seed = seed
        self.rotation = rotation
        self.latency = latency
        self.names = list(names) if names is not None else [a.name for a in agents]
        if deal_override is not None:
            self.deck, hands = deal_override[0], copy.deepcopy(deal_override[1])
        else:
            self.deck, hands = deal(cfg, random.Random(seed))
        seat_hands = [list(hands[(i + rotation) % n]) for i in range(n)]
        self.initial_hands = copy.deepcopy(seat_hands)
        self.market = Market(seat_hands, [cfg.starting_chips - cfg.ante] * n)
        self.rejections: list[list[tuple[int, Action, str]]] = [[] for _ in range(n)]
        self._pending: list[tuple[int, list[Action]] | None] = [None] * n
        self.errors = [0] * n  # agent 抛异常的次数
        # 实时模式下慢速 agent（LLM）在线程里推理，时钟不等它
        self.executor = executor
        self._inflight: list[Future | None] = [None] * n
        self._order_rng = random.Random(f"{seed}-order")
        self._latency_rng = random.Random(f"{seed}-latency")
        self.tick = 0
        self.done = cfg.num_ticks <= 0
        self._record: GameRecord | None = None
        for i, a in enumerate(agents):
            a.on_game_start(GameStartInfo(i, n, cfg, tuple(self.names), tuple(seat_hands[i])))

    # ---- 观测 ----
    def observe(self, seat: int) -> Observation:
        return build_observation(self.market, seat, self.tick, self.cfg, self.rejections[seat])

    def _safe_act(self, seat: int, obs: Observation) -> list[Action]:
        try:
            acts = self.agents[seat].act(obs)
        except Exception:  # bot 出错按本拍不动作处理
            log.warning("agent %s (席位 %d) 出错", self.names[seat], seat, exc_info=True)
            self.errors[seat] += 1
            return []
        if not isinstance(acts, (list, tuple)):
            return []
        valid: list[Action] = []
        for a in acts:
            if not isinstance(a, ACTION_TYPES):
                continue
            norm = normalize_action(a)
            if norm is None:  # 字段非法：记为 bad_action，不让它进入引擎
                self.rejections[seat].append((self.tick, a, "bad_action"))
            else:
                valid.append(norm)
        return valid[: self.cfg.max_actions_per_tick]

    def _decide(self, seat: int, t: int) -> None:
        if self.agents[seat].measured_latency:
            self._decide_slow(seat, t)
            return
        actions = self._safe_act(seat, self.observe(seat))
        delay = self.latency.sample(seat, self._latency_rng) if self.latency else 0
        self._pending[seat] = (t + delay, actions)

    def _decide_slow(self, seat: int, t: int) -> None:
        """慢速 agent：批量模式按实测耗时折算延迟；实时模式提交到线程，想好了才执行。"""
        if self.executor is None:
            t0 = time.perf_counter()
            actions = self._safe_act(seat, self.observe(seat))
            delay = math.ceil((time.perf_counter() - t0) * 1000 / self.cfg.tick_ms)
            self._pending[seat] = (t + delay, actions)
            return
        fut = self._inflight[seat]
        if fut is None:
            self._inflight[seat] = self.executor.submit(self._safe_act, seat, self.observe(seat))
        elif fut.done():
            self._inflight[seat] = None
            try:
                actions = fut.result()
            except Exception:
                actions = []
            self._pending[seat] = (t, actions)

    # ---- 一拍 ----
    def step(self) -> None:
        if self.done:
            return
        t = self.tick
        n = self.cfg.num_players
        # 1. 决策：空闲席位基于同一快照做决定
        for seat in range(n):
            if self._pending[seat] is None:
                self._decide(seat, t)
        # 2. 执行：随机席位顺序执行到期动作
        order = list(range(n))
        self._order_rng.shuffle(order)
        for seat in order:
            p = self._pending[seat]
            if p is None or p[0] > t:
                continue
            for a in p[1]:
                try:
                    reason = self.market.apply(seat, a, t)
                except Exception:  # 兜底：任何意外都按无效动作处理，不中断对局
                    log.exception("applying %r for seat %d failed", a, seat)
                    reason = "bad_action"
                if reason is not None:
                    self.rejections[seat].append((t, a, reason))
            self._pending[seat] = None
        # 3. 推进时钟
        self.tick += 1
        if self.tick >= self.cfg.num_ticks:
            self.done = True

    def run(self) -> GameRecord:
        while not self.done:
            self.step()
        return self.finish()

    def finish(self) -> GameRecord:
        """结算（只执行一次），通知 agent，返回对局记录。"""
        if self._record is not None:
            return self._record
        s = settle(self.deck, self.market.hands, self.market.chips, self.cfg)
        final_hands = copy.deepcopy(self.market.hands)
        beliefs: list[list[float] | None] = []
        agent_stats: list[dict] = []
        for i, a in enumerate(self.agents):
            try:
                a.on_game_end(GameResult(i, self.deck, copy.deepcopy(self.initial_hands), copy.deepcopy(final_hands), s))
            except Exception:
                log.warning("agent %s on_game_end 出错", self.names[i], exc_info=True)
            try:
                b = a.belief()
                beliefs.append(list(b) if b is not None else None)
            except Exception:
                beliefs.append(None)
            counters: dict = {"errors": self.errors[i], "rejections": len(self.rejections[i])}
            try:
                counters.update(a.stats() or {})
            except Exception:
                pass
            agent_stats.append(counters)
        self._record = GameRecord(
            seed=self.seed, rotation=self.rotation, cfg=self.cfg, names=list(self.names), deck=self.deck,
            initial_hands=copy.deepcopy(self.initial_hands), final_hands=final_hands,
            events=list(self.market.events), settlement=s, beliefs=beliefs, agent_stats=agent_stats,
        )
        return self._record

    # ---- 给网页的公开状态 ----
    def public_state(self, viewer: int | None, reveal: bool) -> dict:
        m = self.market
        return {
            "tick": self.tick,
            "num_ticks": self.cfg.num_ticks,
            "tick_ms": self.cfg.tick_ms,
            "names": list(self.names),
            "chips": list(m.chips),
            "card_counts": [sum(h) for h in m.hands],
            "book": {
                SUIT_CODE[s]: {"bid": _quote_json(m.bids[s]), "offer": _quote_json(m.offers[s]),
                               "last": m.last_price[s]}
                for s in Suit
            },
            "trades": [
                {"tick": t.tick, "suit": SUIT_CODE[t.suit], "price": t.price, "buyer": t.buyer, "seller": t.seller}
                for t in reversed(m.trades[-RECENT_TRADES:])
            ],
            "hands": [list(h) if (reveal or i == viewer) else None for i, h in enumerate(m.hands)],
            "viewer": viewer,
        }
