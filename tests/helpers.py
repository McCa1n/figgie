"""测试辅助：快速构造观测与开局信息。"""
from figgie.agents.base import GameStartInfo
from figgie.engine.observation import Observation
from figgie.engine.types import GameConfig


def make_obs(seat=0, hand=(3, 3, 2, 2), chips=(300,) * 4, bids=(None,) * 4, offers=(None,) * 4,
             tick=0, events=()):
    cfg = GameConfig()
    return Observation(seat=seat, tick=tick, num_ticks=cfg.num_ticks, tick_ms=cfg.tick_ms,
                       hand=tuple(hand), chips=tuple(chips), card_counts=(10,) * len(chips),
                       bids=tuple(bids), offers=tuple(offers), events=list(events), rejections=[])


def start_info(seat=0, hand=(3, 3, 2, 2), n=4):
    cfg = GameConfig(num_players=n)
    return GameStartInfo(seat, n, cfg, tuple(f"p{i}" for i in range(n)), tuple(hand))
