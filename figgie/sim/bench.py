"""基准评测：把候选 agent 在固定对手阵容和同桌对抗下跑复式统计，保存结果 JSON。"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from figgie.agents.registry import get_spec
from figgie.engine.types import GameConfig
from figgie.sim import storage
from figgie.sim.run import print_table
from figgie.sim.runner import run_duplicate
from figgie.sim.stats import AgentStats, summarize

LINEUPS: list[tuple[str, list[str]]] = [
    ("L1(bayes,ls,mm)", ["bayes", "long_suit", "market_maker"]),
    ("L2(bayesx2,sniper)", ["bayes", "bayes", "sniper"]),
    ("L3(lstm,bayes,ls)", ["rl_lstm", "bayes", "long_suit"]),
]
DEFAULT_H2H = "ev_bot,gbdt,rl_lstm,bayes"


def _is_available(name: str) -> bool:
    try:
        return bool(get_spec(name).available())
    except Exception:
        return False


def _fmt_cell(s: AgentStats | None) -> str:
    if s is None:
        return "-"
    if s.ci_low is None or s.ci_high is None:
        return f"{s.mean_pnl:+.2f} [n/a]"
    return f"{s.mean_pnl:+.2f} [{s.ci_low:+.1f},{s.ci_high:+.1f}]"


def format_matrix(candidates: list[str], lineups: list[tuple[str, list[str]]],
                  matrix: dict[str, dict[str, dict]]) -> str:
    cols = [name for name, _ in lineups]
    w_cand = max([12] + [len(c) for c in candidates])
    w_col = 22
    header = f"{'candidate':<{w_cand}}" + "".join(f"{c:>{w_col}}" for c in cols)
    lines = [header]
    for cand in candidates:
        row = f"{cand:<{w_cand}}"
        for col in cols:
            entry = matrix.get(cand, {}).get(col)
            if entry is None:
                cell = "-"
            elif entry["ci_low"] is None:
                cell = f"{entry['mean_pnl']:+.2f} [n/a]"
            else:
                cell = f"{entry['mean_pnl']:+.2f} [{entry['ci_low']:+.1f},{entry['ci_high']:+.1f}]"
            row += f"{cell:>{w_col}}"
        lines.append(row)
    return "\n".join(lines)


def run_bench(
    candidates: list[str],
    deals: int = 300,
    seed: int = 12345,
    workers: int = 1,
    duration_s: float = 240.0,
    h2h: list[str] | None = None,
    save_dir: Path | None = None,
) -> dict:
    """运行所有可用候选在固定阵容与同桌对抗中的基准评测，并保存 JSON。"""
    active_cands: list[str] = []
    skipped: list[str] = []
    for c in candidates:
        if c in active_cands:
            continue
        if _is_available(c):
            active_cands.append(c)
        else:
            skipped.append(c)
            print(f"[bench] skip unavailable candidate: {c}", flush=True)
    if "bayes" not in active_cands and _is_available("bayes"):
        active_cands.append("bayes")

    cfg = GameConfig(num_players=4, duration_s=duration_s)
    active_lineups = [(lname, opps) for lname, opps in LINEUPS if all(_is_available(o) for o in opps)]
    matrix: dict[str, dict[str, dict]] = {c: {} for c in active_cands}

    t0 = time.perf_counter()
    for cand in active_cands:
        for lname, opps in active_lineups:
            lineup = [cand] + list(opps)
            print(f"[bench] running {cand} vs {','.join(opps)} ({deals} deals)...", flush=True)
            recs = run_duplicate(lineup, deals=deals, seed=seed, cfg=cfg, workers=workers)
            st = summarize(recs)
            matrix[cand][lname] = asdict(st[0])

    print("\n=== Candidate x Lineup (Seat-0 P&L / game, 95% CI) ===")
    print(format_matrix(active_cands, active_lineups, matrix))

    h2h_list = list(h2h) if h2h is not None else [a.strip() for a in DEFAULT_H2H.split(",") if a.strip()]
    h2h_stats: list[dict] = []
    if len(h2h_list) == 4 and all(_is_available(a) for a in h2h_list):
        print(f"\n=== H2H ({','.join(h2h_list)}, {deals} deals) ===", flush=True)
        recs = run_duplicate(h2h_list, deals=deals, seed=seed, cfg=cfg, workers=workers)
        st = summarize(recs)
        print_table(st)
        h2h_stats = [asdict(s) for s in st]
    else:
        missing = [a for a in h2h_list if not _is_available(a)]
        print(f"\n[bench] skip H2H ({','.join(h2h_list)}): unavailable {missing}", flush=True)

    now = datetime.now()
    out_dir = save_dir if save_dir is not None else (storage.runs_dir() / "bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{now:%Y%m%d-%H%M%S}.json"
    k = 2
    while out_path.exists():
        out_path = out_dir / f"{now:%Y%m%d-%H%M%S}_{k}.json"
        k += 1

    payload = {
        "time": now.isoformat(timespec="seconds"),
        "deals": deals,
        "seed": seed,
        "duration_s": duration_s,
        "candidates": active_cands,
        "skipped": skipped,
        "lineups": [{"name": ln, "opponents": opps} for ln, opps in active_lineups],
        "matrix": matrix,
        "h2h_agents": h2h_list,
        "h2h": h2h_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["path"] = str(out_path)
    print(f"\n[bench] saved: {out_path} ({payload['elapsed_s']}s)", flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Figgie round-2 benchmark")
    ap.add_argument("--candidates", required=True, help="comma-separated candidate agent names")
    ap.add_argument("--deals", type=int, default=300)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--duration-s", type=float, default=240.0)
    ap.add_argument("--h2h", default=DEFAULT_H2H, help="4 comma-separated agents for head-to-head table")
    args = ap.parse_args(argv)

    cands = [c.strip() for c in args.candidates.split(",") if c.strip()]
    h2h = [c.strip() for c in args.h2h.split(",") if c.strip()]
    run_bench(cands, deals=args.deals, seed=args.seed, workers=args.workers,
              duration_s=args.duration_s, h2h=h2h)


if __name__ == "__main__":
    main()
