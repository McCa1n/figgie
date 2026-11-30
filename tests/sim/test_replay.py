from figgie.engine.types import GameConfig
from figgie.sim.replay import replay_frames
from figgie.sim.runner import play_game


def test_replay_ends_at_final_state():
    r = play_game(["bayes", "market_maker", "sniper", "random"], seed=2, cfg=GameConfig(duration_s=20.0))
    frames = replay_frames(r)
    assert frames[0]["tick"] == 0 and frames[-1]["hands"] == r.final_hands
    assert frames[-1]["result"]["pnl"] == r.settlement.pnl
    n_trades = sum(e.kind == "trade" for e in r.events)
    assert len(frames[-1]["trades"]) == min(30, n_trades)
    assert frames[-1]["chips"] == [c - p for c, p in zip(r.settlement.final_chips,
                                                          [a + b for a, b in zip(r.settlement.card_payouts,
                                                                                 r.settlement.bonus_payouts)])]
    assert [f["tick"] for f in frames] == sorted(f["tick"] for f in frames)
