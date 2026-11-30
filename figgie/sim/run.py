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
    print(f"{'agent':<16}{'P&L/game':>10}{'95% CI':>20}{'win':>8}{'trades':>9}{'goal%':>9}{'guess':>8}")
    for s in stats:
        ci = "n/a (<2 deals)" if s.ci_low is None else f"[{s.ci_low:+.1f}, {s.ci_high:+.1f}]"
        acc = "-" if s.goal_guess_acc is None else f"{s.goal_guess_acc:.0%}"
        print(f"{s.label:<16}{s.mean_pnl:>+10.2f}{ci:>20}{s.win_rate:>8.0%}{s.trades_per_game:>9.1f}"
              f"{s.goal_share:>9.0%}{acc:>8}")
    for s in stats:
        note = counters_note(s.counters)
        if note:
            print(f"  {s.label}: {note}")


def counters_note(c: dict) -> str:
    """只在有异常或是 LLM 时给一行说明。"""
    parts = []
    if c.get("calls"):
        parts.append(f"{c['calls']:.0f} LLM calls/game, parse failures {c.get('parse_failures', 0) / c['calls']:.0%}")
    if c.get("errors"):
        parts.append(f"{c['errors']:.1f} errors/game")
    if parts:
        parts.append(f"{c.get('rejections', 0):.1f} rejected actions/game")
    return "; ".join(parts)


def print_game(r) -> None:
    print(f"deck: 12-card={SUIT_CODE[r.deck.long_suit]} 8-card={SUIT_CODE[r.deck.short_suit]} "
          f"goal={SUIT_CODE[r.settlement.goal]}")
    for i, h in enumerate(r.initial_hands):
        print(f"  {r.names[i]:<14} start " + " ".join(f"{SUIT_CODE[s]}:{h[s]}" for s in range(4)))
    for e in r.events:
        if e.kind == "trade":
            sec = e.tick * r.cfg.tick_ms / 1000
            print(f"  {sec:6.2f}s  {SUIT_CODE[e.suit]} @{e.price:<3} {r.names[e.other]} -> {r.names[e.player]}")
    s = r.settlement
    for i, name in enumerate(r.names):
        print(f"  {name:<14} goal cards {s.goal_counts[i]:>2}  payout {s.card_payouts[i]:>5.0f}  "
              f"bonus {s.bonus_payouts[i]:>6.2f}  P&L {s.pnl[i]:>+8.2f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Figgie batch stats (duplicate format)")
    ap.add_argument("--agents", required=True, help="comma-separated, 4 or 5 agents")
    ap.add_argument("--deals", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--show", action="store_true", help="print the first game's trades and settlement")
    args = ap.parse_args(argv)

    names = [a.strip() for a in args.agents.split(",") if a.strip()]
    cfg = GameConfig(num_players=len(names))
    t0 = time.perf_counter()
    last = [0]

    def progress(done: int, total: int) -> None:
        pct = done * 10 // total
        if pct > last[0]:
            last[0] = pct
            print(f"  progress {done}/{total}", flush=True)

    records = run_duplicate(names, args.deals, args.seed, cfg, args.workers, progress)
    stats = summarize(records)
    if args.show:
        print_game(records[0])
    print_table(stats)
    if not args.no_save:
        print(f"saved: {storage.runs_dir() / storage.save_run(names, records, stats, cfg, args.seed)}")
    print(f"took {time.perf_counter() - t0:.1f}s for {len(records)} games")


if __name__ == "__main__":
    main()
