"""实时对局：按真实时间推进节拍，通过 WebSocket 推送公开状态。"""
from __future__ import annotations

import asyncio
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Awaitable, Callable
from dataclasses import replace

from figgie.agents.human import HumanAgent
from figgie.agents.registry import make_agent
from figgie.engine.game import Game
from figgie.engine.latency import live_latency
from figgie.engine.types import Action, Bid, Cancel, CancelAll, GameConfig, Offer, Side, suit_from_code
from figgie.sim.storage import result_json, save_live_game

log = logging.getLogger(__name__)
Send = Callable[[dict], Awaitable[None]]

REJECT_MSG: dict[str, str] = {
    "bad_price": "Price must be a whole number of at least 1",
    "insufficient_chips": "Not enough cash",
    "no_card": "You have no cards of that suit",
    "self_cross": "That would trade against your own quote",
    "not_improving": "Your quote must beat the current best price",
    "ioc_unfilled": "The quote moved before your order arrived; nothing traded",
    "nothing_to_cancel": "No quote to cancel",
    "not_owner": "You can only cancel your own quotes",
    "bad_action": "Invalid action",
}


def parse_ui_action(d: dict) -> Action:
    """网页动作 → 引擎动作。买/卖按钮是"立即成交否则作废"。"""
    kind = d.get("kind")
    if kind == "cancel_all":
        return CancelAll()
    suit = suit_from_code(d.get("suit", ""))
    if kind == "cancel":
        return Cancel(suit, Side(d.get("side")))
    price = d.get("price")
    if isinstance(price, bool) or not isinstance(price, (int, float)) or price != int(price):
        raise ValueError("Price must be a whole number")
    price = int(price)
    if kind == "bid":
        return Bid(suit, price)
    if kind == "offer":
        return Offer(suit, price)
    if kind == "buy":
        return Bid(suit, price, ioc=True)
    if kind == "sell":
        return Offer(suit, price, ioc=True)
    raise ValueError(f"Unknown action: {kind!r}")


class LiveTable:
    def __init__(self, opponents: list[str], human: bool, speed: str, cfg: GameConfig, seed: int, send: Send) -> None:
        agents = ([HumanAgent()] if human else []) + [
            make_agent(name, seed=seed * 1000 + i) for i, name in enumerate(opponents)
        ]
        if len(agents) not in (4, 5):
            raise ValueError("A table needs 4 or 5 players")
        self.cfg = replace(cfg, num_players=len(agents))
        self.human_seat: int | None = 0 if human else None
        latency = live_latency(speed, agents, self.human_seat, self.cfg.tick_ms)
        self.executor = ThreadPoolExecutor(max_workers=2)  # LLM 等慢速 agent 在线程里推理
        self.game = Game(agents, self.cfg, seed=seed, latency=latency, names=[a.name for a in agents],
                         executor=self.executor)
        self.send = send
        self.paused = False
        self.stopped = False
        self.reveal = False
        self._sent_rejections = 0

    def submit(self, d: dict) -> None:
        if self.human_seat is None:
            raise ValueError("You are spectating and cannot place orders")
        human = self.game.agents[self.human_seat]
        assert isinstance(human, HumanAgent)
        human.submit(parse_ui_action(d))

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def stop(self) -> None:
        self.stopped = True

    def state_msg(self) -> dict:
        reveal = self.reveal and self.human_seat is None  # 上桌时不允许看别人手牌
        return {"type": "state", **self.game.public_state(self.human_seat, reveal),
                "paused": self.paused, "human_seat": self.human_seat}

    async def _send_rejections(self) -> None:
        if self.human_seat is None:
            return
        rej = self.game.rejections[self.human_seat]
        for _tick, _action, reason in rej[self._sent_rejections:]:
            await self.send({"type": "rejected", "reason": reason, "message": REJECT_MSG.get(reason, reason)})
        self._sent_rejections = len(rej)

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        tick_s = self.cfg.tick_ms / 1000
        deadline = loop.time()
        try:
            while not self.stopped and not self.game.done:
                if self.paused:
                    await self.send(self.state_msg())
                    await asyncio.sleep(0.2)
                    deadline = loop.time()  # 恢复后不补跑暂停期间的拍
                    continue
                self.game.step()
                await self.send(self.state_msg())
                await self._send_rejections()
                deadline += tick_s
                await asyncio.sleep(max(0.0, deadline - loop.time()))
            if self.game.done and not self.stopped:
                rec = self.game.finish()
                save_live_game(rec, self.human_seat)
                await self.send({"type": "end", "result": result_json(rec), "human_seat": self.human_seat})
        except Exception:
            log.info("实时对局结束（连接断开或出错）", exc_info=True)
        finally:
            self.stopped = True
            self.executor.shutdown(wait=False, cancel_futures=True)


class LiveManager:
    """任何时刻只有一张桌在跑。"""

    def __init__(self) -> None:
        self.table: LiveTable | None = None
        self.task: asyncio.Task | None = None

    async def start(self, msg: dict, send: Send) -> None:
        await self.stop()
        cfg = GameConfig(duration_s=float(msg.get("duration_s", 240.0)), tick_ms=int(msg.get("tick_ms", 250)))
        seed = msg.get("seed")
        if seed is None:
            seed = random.randrange(1 << 30)
        self.table = LiveTable(list(msg.get("opponents", [])), bool(msg.get("human", True)),
                               str(msg.get("speed", "instant")), cfg, int(seed), send)
        self.task = asyncio.create_task(self.table.run())

    async def stop(self) -> None:
        if self.table is not None:
            self.table.stop()
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except BaseException:  # noqa: BLE001  取消或已出错都可以忽略
                pass
        self.table, self.task = None, None

    def running_count(self) -> int:
        return int(self.task is not None and not self.task.done())
