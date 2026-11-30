"""命令行：python -m figgie.sim.run --agents bayes,market_maker,sniper,random --deals 500"""
from __future__ import annotations

import argparse
import os
import time

from figgie.engine.types import SUIT_CODE, GameConfig
from figgie.sim import storage
from figgie.sim.runner import run_duplicate
from figgie.sim.stats import summarize


def print_table(stats) -> None:
    print(f"{'agent':<16}{'盈亏/局':>10}{'95%区间':>20}{'胜率':>8}{'成交/局':>9}{'目标持有':>9}{'猜中率':>8}")
    for s in stats:
        ci = f"[{s.ci_low:+.1f}, {s.ci_high:+.1f}]"
        acc = "-" if s.goal_guess_acc is None else f"{s.goal_guess_acc:.0%}"
        print(f"{s.label:<16}{s.mean_pnl:>+10.2f}{ci:>20}{s.win_rate:>8.0%}{s.trades_per_game:>9.1f}"
              f"{s.goal_share:>9.0%}{acc:>8}")


def print_game(r) -> None:
    print(f"牌堆: 12 张={SUIT_CODE[r.deck.long_suit]} 8 张={SUIT_CODE[r.deck.short_suit]} "
          f"目标={SUIT_CODE[r.settlement.goal]}")
    for i, h in enumerate(r.initial_hands):
        print(f"  {r.names[i]:<14} 开局 " + " ".join(f"{SUIT_CODE[s]}:{h[s]}" for s in range(4)))
    for e in r.events:
        if e.kind == "trade":
            sec = e.tick * r.cfg.tick_ms / 1000
            print(f"  {sec:6.2f}s  {SUIT_CODE[e.suit]} @{e.price:<3} {r.names[e.other]} -> {r.names[e.player]}")
    s = r.settlement
    for i, name in enumerate(r.names):
        print(f"  {name:<14} 目标牌 {s.goal_counts[i]:>2}  收入 {s.card_payouts[i]:>5.0f}  "
              f"奖金 {s.bonus_payouts[i]:>6.2f}  盈亏 {s.pnl[i]:>+8.2f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Figgie 批量统计（复式赛制）")
    ap.add_argument("--agents", required=True, help="逗号分隔，4 或 5 个")
    ap.add_argument("--deals", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--show", action="store_true", help="打印第一局的成交与结算")
    args = ap.parse_args(argv)

    names = [a.strip() for a in args.agents.split(",") if a.strip()]
    cfg = GameConfig(num_players=len(names))
    t0 = time.perf_counter()
    last = [0]

    def progress(done: int, total: int) -> None:
        pct = done * 10 // total
        if pct > last[0]:
            last[0] = pct
            print(f"  进度 {done}/{total}", flush=True)

    records = run_duplicate(names, args.deals, args.seed, cfg, args.workers, progress)
    stats = summarize(records)
    if args.show:
        print_game(records[0])
    print_table(stats)
    if not args.no_save:
        print(f"已保存: {storage.runs_dir() / storage.save_run(names, records, stats, cfg, args.seed)}")
    print(f"耗时 {time.perf_counter() - t0:.1f}s，共 {len(records)} 局")


if __name__ == "__main__":
    main()
