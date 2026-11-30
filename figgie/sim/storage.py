"""对局记录的序列化与 runs/ 目录读写。"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from figgie.engine.deck import DeckConfig
from figgie.engine.game import GameRecord
from figgie.engine.settle import Settlement
from figgie.engine.types import SUIT_CODE, Event, GameConfig, Side, Suit

LIVE = "live"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_\-#.]+$")


def runs_dir() -> Path:
    """每次调用时读取 FIGGIE_RUNS_DIR，未设置则为 runs/。"""
    return Path(os.environ.get("FIGGIE_RUNS_DIR", "runs"))


def _check_id(x: str) -> str:
    if not _SAFE_ID.match(x) or x in (".", ".."):
        raise FileNotFoundError(f"invalid id: {x!r}")
    return x


# ---- 记录 <-> JSON ----
def record_to_json(r: GameRecord) -> dict:
    s = r.settlement
    return {
        "seed": r.seed,
        "rotation": r.rotation,
        "cfg": asdict(r.cfg),
        "names": list(r.names),
        "deck": [int(r.deck.long_suit), int(r.deck.short_suit)],
        "initial_hands": r.initial_hands,
        "final_hands": r.final_hands,
        "events": [
            [e.tick, e.kind, e.player, -1 if e.suit is None else int(e.suit),
             "" if e.side is None else e.side.value, e.price, e.other]
            for e in r.events
        ],
        "settlement": {
            "goal": int(s.goal), "goal_counts": s.goal_counts, "card_payouts": s.card_payouts,
            "bonus_payouts": s.bonus_payouts, "final_chips": s.final_chips, "pnl": s.pnl,
        },
        "beliefs": r.beliefs,
        "agent_stats": r.agent_stats,
    }


def record_from_json(d: dict) -> GameRecord:
    s = d["settlement"]
    return GameRecord(
        seed=d["seed"],
        rotation=d["rotation"],
        cfg=GameConfig(**d["cfg"]),
        names=list(d["names"]),
        deck=DeckConfig(Suit(d["deck"][0]), Suit(d["deck"][1])),
        initial_hands=d["initial_hands"],
        final_hands=d["final_hands"],
        events=[
            Event(t, k, p, None if su < 0 else Suit(su), Side(sd) if sd else None, px, o)
            for t, k, p, su, sd, px, o in d["events"]
        ],
        settlement=Settlement(Suit(s["goal"]), s["goal_counts"], s["card_payouts"], s["bonus_payouts"],
                              s["final_chips"], s["pnl"]),
        beliefs=d["beliefs"],
        agent_stats=d.get("agent_stats", []),
    )


# ---- 批量运行 ----
def _new_dir(base: Path, stem: str) -> Path:
    path, k = base / stem, 2
    while path.exists():
        path, k = base / f"{stem}_{k}", k + 1
    path.mkdir(parents=True)
    return path


def save_run(agent_names, records, stats, cfg: GameConfig, seed: int, keep_games: int = 50) -> str:
    now = datetime.now()
    path = _new_dir(runs_dir(), f"{now:%Y%m%d-%H%M%S}_{'-'.join(agent_names)}")
    summary = {
        "run_id": path.name,
        "time": now.isoformat(timespec="seconds"),
        "agents": list(agent_names),
        "games": len(records),
        "deals": len(records) // max(1, cfg.num_players),
        "seed": seed,
        "cfg": asdict(cfg),
        "stats": [asdict(s) for s in stats],
        "saved_games": min(keep_games, len(records)),
    }
    (path / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(path / "games.jsonl", "w", encoding="utf-8") as f:
        for r in records[:keep_games]:
            f.write(json.dumps(record_to_json(r), ensure_ascii=False) + "\n")
    return path.name


def list_runs() -> list[dict]:
    base = runs_dir()
    if not base.exists():
        return []
    out = []
    for p in sorted(base.iterdir(), key=lambda p: p.name, reverse=True):
        if p.name != LIVE and (p / "summary.json").exists():
            out.append(json.loads((p / "summary.json").read_text(encoding="utf-8")))
    return out


def load_summary(run_id: str) -> dict:
    path = runs_dir() / _check_id(run_id) / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_game(run_id: str, index: int) -> GameRecord:
    path = runs_dir() / _check_id(run_id) / "games.jsonl"
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == index:
                return record_from_json(json.loads(line))
    raise IndexError(f"game {index} not found")


# ---- 实时对局（我的战绩） ----
def save_live_game(record: GameRecord, human_seat: int | None) -> str:
    now = datetime.now()
    base = runs_dir() / LIVE
    base.mkdir(parents=True, exist_ok=True)
    stem, k = f"{now:%Y%m%d-%H%M%S}", 2
    game_id = stem
    while (base / f"{game_id}.json").exists():
        game_id, k = f"{stem}_{k}", k + 1
    data = {"id": game_id, "time": now.isoformat(timespec="seconds"), "human_seat": human_seat,
            "record": record_to_json(record)}
    (base / f"{game_id}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return game_id


def load_live_game(game_id: str) -> tuple[GameRecord, int | None]:
    data = json.loads((runs_dir() / LIVE / f"{_check_id(game_id)}.json").read_text(encoding="utf-8"))
    return record_from_json(data["record"]), data["human_seat"]


def live_history() -> dict:
    base = runs_dir() / LIVE
    items = []
    if base.exists():
        for p in sorted(base.glob("*.json"), key=lambda p: p.name, reverse=True):
            data = json.loads(p.read_text(encoding="utf-8"))
            seat = data.get("human_seat")
            if seat is None:
                continue
            rec = data["record"]
            items.append({"id": data["id"], "time": data["time"], "pnl": rec["settlement"]["pnl"][seat],
                          "names": rec["names"]})
    mean = sum(i["pnl"] for i in items) / len(items) if items else 0.0
    return {"games": len(items), "mean_pnl": mean, "items": items}


def result_json(r: GameRecord) -> dict:
    """终局结算摘要（网页结束弹层与回放共用）。"""
    s = r.settlement
    return {
        "names": list(r.names),
        "goal": SUIT_CODE[s.goal],
        "deck": {"long": SUIT_CODE[r.deck.long_suit], "short": SUIT_CODE[r.deck.short_suit]},
        "initial_hands": r.initial_hands,
        "hands": r.final_hands,
        "goal_counts": s.goal_counts,
        "card_payouts": s.card_payouts,
        "bonus_payouts": s.bonus_payouts,
        "pnl": s.pnl,
    }
