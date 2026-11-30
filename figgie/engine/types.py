"""基础类型：花色、方向、动作、报价、成交、事件、对局配置。"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum


class Suit(IntEnum):
    SPADES = 0
    CLUBS = 1
    HEARTS = 2
    DIAMONDS = 3


SUITS = tuple(Suit)
SUIT_CODE = "SCHD"
SUIT_SYMBOL = "♠♣♥♦"
_SUIT_NAMES = ("spades", "clubs", "hearts", "diamonds")


def suit_from_code(code: str) -> Suit:
    """接受 S/spades/♠ 等写法（大小写不敏感）。"""
    c = str(code).strip().lower()
    for s in Suit:
        if c in (SUIT_CODE[s].lower(), _SUIT_NAMES[s], SUIT_SYMBOL[s], _SUIT_NAMES[s][:-1]):
            return s
    raise ValueError(f"Unknown suit: {code!r}")


def same_color(s: Suit) -> Suit:
    """同颜色的另一个花色：♠↔♣，♥↔♦。"""
    return Suit(int(s) ^ 1)


class Side(str, Enum):
    BID = "bid"
    OFFER = "offer"


# ---- 动作（只有四种） ----
@dataclass(frozen=True)
class Bid:
    suit: Suit
    price: int
    ioc: bool = False  # True：立即成交，否则作废


@dataclass(frozen=True)
class Offer:
    suit: Suit
    price: int
    ioc: bool = False


@dataclass(frozen=True)
class Cancel:
    suit: Suit
    side: Side


@dataclass(frozen=True)
class CancelAll:
    pass


Action = Bid | Offer | Cancel | CancelAll
ACTION_TYPES = (Bid, Offer, Cancel, CancelAll)


@dataclass(frozen=True)
class Quote:
    player: int
    price: int


@dataclass(frozen=True)
class Trade:
    tick: int
    suit: Suit
    price: int
    buyer: int
    seller: int


@dataclass(frozen=True)
class Event:
    """公开事件。kind ∈ {"quote","cancel","trade","clear"}。
    trade 事件：player=买方，other=卖方，side=主动方方向。"""
    tick: int
    kind: str
    player: int = -1
    suit: Suit | None = None
    side: Side | None = None
    price: int = 0
    other: int = -1


@dataclass(frozen=True)
class GameConfig:
    num_players: int = 4
    duration_s: float = 240.0
    tick_ms: int = 250
    starting_chips: int = 350
    max_actions_per_tick: int = 8

    def __post_init__(self) -> None:
        if self.num_players not in (4, 5):
            raise ValueError("Figgie needs 4 or 5 players")

    @property
    def ante(self) -> int:
        return 50 if self.num_players == 4 else 40

    @property
    def hand_size(self) -> int:
        return 10 if self.num_players == 4 else 8

    @property
    def pot(self) -> int:
        return self.ante * self.num_players  # 恒为 200

    @property
    def num_ticks(self) -> int:
        return int(round(self.duration_s * 1000)) // self.tick_ms
