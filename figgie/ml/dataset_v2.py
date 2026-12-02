"""生成 round-2 DAgger 数据集：同时产出 54 维 goal-v2（3 类目标）与 62 维 val-v1（事后边际收益）。"""
from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from figgie.agents.ev import EVResult, from_tracker
from figgie.agents.ev_bot import _reweight_post
from figgie.agents.gbdt_bot import GBDTAgent
from figgie.agents.registry import get_spec, make_agent
from figgie.engine.deck import DeckConfig
from figgie.engine.game import Game
from figgie.engine.observation import Observation
from figgie.engine.settle import GOAL_CARD_PAYOUT
from figgie.engine.types import Action, Bid, GameConfig, Offer, Side, Suit
from figgie.ml.paths import goal_model_path, load_goal_model

from .features import GoalFeatureState
from .features_v2 import (
    FEATURE_NAMES_V2,
    FEATURE_VERSION_V2,
    VAL_FEATURE_NAMES,
    VAL_FEATURE_VERSION,
    GoalFeatureStateV2,
    build_val_rows,
)

DATA_POOL_V2: dict[str, float] = {
    "gbdt": 0.20,
    "gbdt_noisy": 0.12,
    "ev_bot": 0.15,
    "bayes": 0.15,
    "rl_lstm": 0.08,
    "long_suit": 0.10,
    "market_maker": 0.10,
    "sniper": 0.05,
    "random": 0.05,
}
_HARD_LINEUP = ("gbdt", "ev_bot", "bayes", "gbdt_noisy")


class _NoisyGBDT(GBDTAgent):
    """仅用于数据生成探索的加噪 GBDT bot：扩大报价与吃单覆盖面，缓解样本选择偏差。"""

    def __init__(self, seed: int | None = None, model_path: str | None = None) -> None:
        super().__init__(seed=seed, model_path=model_path, edge=2.0, take_edge=1.0)
        self._bias = [0.0] * 4

    def on_game_start(self, info) -> None:
        super().on_game_start(info)
        self._bias = [self.rng.uniform(-4.0, 4.0) for _ in range(4)]

    def act(self, obs: Observation) -> list[Action]:
        assert self.tracker is not None
        changed = self.tracker.update(obs.events)
        if changed:
            self.post = self.tracker.posterior()
            self.values = self.tracker.card_values()
        ev = self._update_ev(obs, changed)
        b_vals = [max(0.0, ev.mv_buy[s] + self._bias[s] + self.rng.uniform(-3.0, 3.0)) for s in range(4)]
        s_vals = [max(0.0, ev.mv_sell[s] + self._bias[s] + self.rng.uniform(-3.0, 3.0)) for s in range(4)]
        acts: list[Action] = []
        take = self.take_action(obs, 0.5, buy_values=b_vals, sell_values=s_vals)
        if take is not None:
            acts.append(take)
        elif self.rng.random() < 0.08:
            # 偶尔在可负担盘口上做轻度探索吃单
            me = obs.seat
            cands: list[Action] = []
            for s in Suit:
                off, bid = obs.offers[s], obs.bids[s]
                if off is not None and off.player != me and off.price <= obs.chips[me] and off.price <= b_vals[s] + 4:
                    cands.append(Bid(s, off.price, ioc=True))
                if bid is not None and bid.player != me and obs.hand[s] > 0 and bid.price >= s_vals[s] - 4:
                    cands.append(Offer(s, bid.price, ioc=True))
            if cands:
                acts.append(self.rng.choice(cands))
        return acts + self.quote_actions(obs, 1.5, buy_values=b_vals, sell_values=s_vals)


def _goal_payoff(hands: list[list[int]], seat: int, goal: int, bonus_total: float) -> float:
    cnt = hands[seat][goal]
    top = max(h[goal] for h in hands)
    winners = sum(1 for h in hands if h[goal] == top)
    return GOAL_CARD_PAYOUT * cnt + (bonus_total / winners if cnt == top else 0.0)


def _payoff_after_move(hands: list[list[int]], src: int, dst: int, seat: int, goal: int, bonus_total: float) -> float:
    moved = [list(h) for h in hands]
    moved[src][goal] -= 1
    moved[dst][goal] += 1
    return _goal_payoff(moved, seat, goal, bonus_total)


def ex_post_marginal(
    deck: DeckConfig,
    final_hands: list[list[int]],
    seat: int,
    suit: int,
    pot: int = 200,
    counterparty: int | None = None,
    trade_side: str | None = None,
) -> tuple[float, float]:
    """计算终局事后真实边际买/卖收益。

    - 非目标花色固定为 (0, 0)。
    - 对真实买单成交（trade_side='buy'），final_hands 已包含该牌，故计算将 1 张牌移回 counterparty 的反事实损失作为 y_buy；
    - 对真实卖单成交（trade_side='sell'），final_hands 已缺少该牌，故计算将 1 张牌从 counterparty 移回 seat 的反事实收益作为 y_sell。
    """
    g = int(deck.goal)
    if int(suit) != g:
        return 0.0, 0.0

    n = len(final_hands)
    opps = [j for j in range(n) if j != seat]
    bonus_total = float(pot - GOAL_CARD_PAYOUT * deck.counts[deck.goal])
    base = _goal_payoff(final_hands, seat, g, bonus_total)

    if counterparty is not None and trade_side == "buy" and final_hands[seat][g] >= 1:
        y_buy = base - _payoff_after_move(final_hands, seat, counterparty, seat, g, bonus_total)
    else:
        tot_opp = sum(final_hands[j][g] for j in opps)
        if tot_opp > 0:
            y_buy = sum(
                (final_hands[j][g] / tot_opp) * (_payoff_after_move(final_hands, j, seat, seat, g, bonus_total) - base)
                for j in opps
                if final_hands[j][g] > 0
            )
        else:
            y_buy = float(GOAL_CARD_PAYOUT)

    if counterparty is not None and trade_side == "sell" and final_hands[counterparty][g] >= 1:
        y_sell = _payoff_after_move(final_hands, counterparty, seat, seat, g, bonus_total) - base
    elif final_hands[seat][g] >= 1:
        weights = [1.0 + final_hands[j][g] for j in opps]
        w_sum = sum(weights)
        y_sell = sum(
            (w / w_sum) * (base - _payoff_after_move(final_hands, seat, j, seat, g, bonus_total))
            for j, w in zip(opps, weights)
        )
    else:
        y_sell = float(GOAL_CARD_PAYOUT)

    return float(y_buy), float(y_sell)


def _active_pool() -> tuple[list[str], list[float]]:
    names, weights = [], []
    for k, w in DATA_POOL_V2.items():
        if k == "gbdt_noisy":
            ok = goal_model_path().exists()
        else:
            try:
                ok = bool(get_spec(k).available())
            except Exception:
                ok = False
        if ok:
            names.append(k)
            weights.append(w)
    return names, weights


def _make_pool_agent(name: str, seed: int, g_path: str | None) -> object:
    if name == "gbdt_noisy":
        return _NoisyGBDT(seed=seed, model_path=g_path)
    if name == "gbdt":
        return GBDTAgent(seed=seed, model_path=g_path)
    return make_agent(name, seed=seed)


def _compute_ev(
    st_v2: GoalFeatureStateV2,
    st_v1: GoalFeatureState | None,
    obs: Observation,
    goal_clf,
) -> EVResult:
    post = st_v2.tracker.posterior()
    if goal_clf is not None and st_v1 is not None:
        raw = np.asarray(goal_clf.predict_proba(st_v1.rows(obs))[:, 1], dtype=np.float64)
        raw = np.clip(raw, 1e-6, None)
        tot = float(raw.sum())
        ov = (raw / tot).tolist() if tot > 0 else [0.25] * 4
        post = _reweight_post(post, st_v2.tracker.goal_probs(), ov)
    return from_tracker(st_v2.tracker, obs, post=post)


def _run_chunk(args: tuple) -> tuple[np.ndarray, ...]:
    gids, seed, every, duration_s, pool_names, pool_weights, g_path_str = args
    cfg = GameConfig(num_players=4, duration_s=duration_s)
    n = cfg.num_players
    has_gbdt = g_path_str is not None and Path(g_path_str).exists()
    goal_clf = load_goal_model(Path(g_path_str))["model"] if has_gbdt else None

    xg_list, xv_list = [], []
    yg_list, yb_list, ys_list = [], [], []
    gid_list, t_list, tr_list = [], [], []

    for gid in gids:
        rng = random.Random(seed * 1_000_003 + gid)
        if gid % 5 == 0 and all((nm == "gbdt_noisy" and has_gbdt) or (nm != "gbdt_noisy" and get_spec(nm).available()) for nm in _HARD_LINEUP):
            names = list(_HARD_LINEUP)
            rng.shuffle(names)
        else:
            names = rng.choices(pool_names, weights=pool_weights, k=n)

        agents = [_make_pool_agent(nm, seed=rng.randrange(1 << 30), g_path=g_path_str) for nm in names]
        game = Game(agents, cfg, seed=seed + gid, rotation=gid % n, names=names)

        st_v2 = [GoalFeatureStateV2(i, game.initial_hands[i], n, cfg.pot) for i in range(n)]
        st_v1 = [GoalFeatureState(i, game.initial_hands[i], n, cfg.pot) for i in range(n)] if goal_clf is not None else None

        # 暂存采样上下文：(goal_row, val_row, seat, suit, t_val, is_trade, counterparty, side_str)
        pending: list[tuple[np.ndarray, np.ndarray, int, int, float, int, int | None, str | None]] = []

        while not game.done:
            tick = game.tick
            t_val = tick / max(1, cfg.num_ticks)
            pre_len = len(game.market.events)
            pre_hands = [list(h) for h in game.market.hands]
            pre_chips = list(game.market.chips)
            pre_counts = tuple(sum(h) for h in pre_hands)
            pre_bids = tuple(game.market.bids)
            pre_offers = tuple(game.market.offers)

            if tick % every == 0:
                for seat in range(n):
                    obs = game.observe(seat)
                    st_v2[seat].update(obs)
                    if st_v1 is not None:
                        st_v1[seat].update(obs)
                    gr = st_v2[seat].rows(obs)
                    ev = _compute_ev(st_v2[seat], st_v1[seat] if st_v1 is not None else None, obs, goal_clf)
                    vr = build_val_rows(gr, ev, obs, float(cfg.starting_chips))
                    for s in range(4):
                        pending.append((gr[s], vr[s], seat, s, t_val, 0, None, None))

            game.step()

            # 为每笔真实成交的买方和卖方记录该花色的一条成交样本（用该拍 step 前的盘面）
            new_events = game.market.events[pre_len:]
            if any(e.kind == "trade" for e in new_events):
                ev_slice = game.market.events[:pre_len]
                for e in new_events:
                    if e.kind != "trade" or e.suit is None:
                        continue
                    su = int(e.suit)
                    for seat_id, cp, side_str in ((e.player, e.other, "buy"), (e.other, e.player, "sell")):
                        if not (0 <= seat_id < n):
                            continue
                        obs_pre = Observation(
                            seat=seat_id,
                            tick=tick,
                            num_ticks=cfg.num_ticks,
                            tick_ms=cfg.tick_ms,
                            hand=tuple(pre_hands[seat_id]),
                            chips=tuple(pre_chips),
                            card_counts=pre_counts,
                            bids=pre_bids,
                            offers=pre_offers,
                            events=ev_slice,
                            rejections=(),
                        )
                        st_v2[seat_id].update(obs_pre)
                        if st_v1 is not None:
                            st_v1[seat_id].update(obs_pre)
                        gr = st_v2[seat_id].rows(obs_pre)
                        ev = _compute_ev(st_v2[seat_id], st_v1[seat_id] if st_v1 is not None else None, obs_pre, goal_clf)
                        vr = build_val_rows(gr, ev, obs_pre, float(cfg.starting_chips))
                        pending.append((gr[su], vr[su], seat_id, su, t_val, 1, cp, side_str))

        rec = game.finish()
        goal = int(rec.deck.goal)
        goal_cls = 1 if rec.deck.counts[rec.deck.goal] == 8 else 2

        for gr_row, vr_row, seat_id, su, t_val, is_tr, cp, side_str in pending:
            xg_list.append(gr_row)
            xv_list.append(vr_row)
            yg_list.append(goal_cls if su == goal else 0)
            yb, ys = ex_post_marginal(
                rec.deck, rec.final_hands, seat_id, su, cfg.pot, counterparty=cp, trade_side=side_str
            )
            yb_list.append(yb)
            ys_list.append(ys)
            gid_list.append(gid)
            t_list.append(t_val)
            tr_list.append(is_tr)

    if not xg_list:
        return (
            np.zeros((0, len(FEATURE_NAMES_V2)), np.float32),
            np.zeros((0, len(VAL_FEATURE_NAMES)), np.float32),
            np.zeros((0,), np.int8),
            np.zeros((0,), np.float32),
            np.zeros((0,), np.float32),
            np.zeros((0,), np.int32),
            np.zeros((0,), np.float32),
            np.zeros((0,), np.int8),
        )
    return (
        np.stack(xg_list).astype(np.float32),
        np.stack(xv_list).astype(np.float32),
        np.asarray(yg_list, dtype=np.int8),
        np.asarray(yb_list, dtype=np.float32),
        np.asarray(ys_list, dtype=np.float32),
        np.asarray(gid_list, dtype=np.int32),
        np.asarray(t_list, dtype=np.float32),
        np.asarray(tr_list, dtype=np.int8),
    )


def generate_dataset_v2(
    games: int = 5000,
    every: int = 24,
    workers: int = 8,
    seed: int = 100,
    duration_s: float = 240.0,
    out_path: Path = Path("data/ml/round2_v2.npz"),
    goal_model: Path | None = None,
    verbose: bool = True,
) -> Path:
    pool_names, pool_weights = _active_pool()
    if not pool_names:
        raise RuntimeError("No available agents in DATA_POOL_V2")

    g_path = goal_model if goal_model is not None else goal_model_path()
    g_path_str = str(g_path) if g_path.exists() else None

    chunk_size = max(1, min(40, (games + max(1, workers) - 1) // max(1, workers)))
    chunks = [list(range(i, min(games, i + chunk_size))) for i in range(0, games, chunk_size)]
    tasks = [(c, seed, every, duration_s, pool_names, pool_weights, g_path_str) for c in chunks]

    t0 = time.perf_counter()
    parts: list[tuple[np.ndarray, ...] | None] = [None] * len(tasks)
    if workers <= 1:
        for i, task in enumerate(tasks):
            parts[i] = _run_chunk(task)
            if verbose and ((i + 1) % 5 == 0 or i + 1 == len(tasks)):
                done_g = sum(len(chunks[j]) for j in range(i + 1))
                print(f"[dataset_v2] {done_g}/{games} games ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        done_g = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_chunk, t): i for i, t in enumerate(tasks)}
            for k, f in enumerate(as_completed(futs), start=1):
                idx = futs[f]
                parts[idx] = f.result()
                done_g += len(chunks[idx])
                if verbose and (k % 10 == 0 or k == len(tasks)):
                    print(f"[dataset_v2] {done_g}/{games} games ({time.perf_counter() - t0:.1f}s)", flush=True)

    valid = [p for p in parts if p is not None and len(p[0]) > 0]
    X_goal = np.concatenate([p[0] for p in valid], axis=0)
    X_val = np.concatenate([p[1] for p in valid], axis=0)
    y_goal3 = np.concatenate([p[2] for p in valid], axis=0)
    y_buy = np.concatenate([p[3] for p in valid], axis=0)
    y_sell = np.concatenate([p[4] for p in valid], axis=0)
    game_id = np.concatenate([p[5] for p in valid], axis=0)
    t_arr = np.concatenate([p[6] for p in valid], axis=0)
    is_trade = np.concatenate([p[7] for p in valid], axis=0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        X_goal=X_goal,
        X_val=X_val,
        y_goal3=y_goal3,
        y_buy=y_buy,
        y_sell=y_sell,
        game_id=game_id,
        t=t_arr,
        is_trade=is_trade,
        feature_version=np.array(FEATURE_VERSION_V2),
        val_feature_version=np.array(VAL_FEATURE_VERSION),
        feature_names=np.array(FEATURE_NAMES_V2),
        val_feature_names=np.array(VAL_FEATURE_NAMES),
    )
    tmp.replace(out_path)
    if verbose:
        mb = out_path.stat().st_size / (1024 * 1024)
        n_tr = int(is_trade.sum())
        print(
            f"[dataset_v2] saved {len(X_goal)} rows (trades={n_tr}) to {out_path} ({mb:.1f} MB, "
            f"{time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return out_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate round-2 DAgger dataset (goal-v2 + val-v1)")
    ap.add_argument("--games", type=int, default=5000)
    ap.add_argument("--every", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--duration-s", type=float, default=240.0)
    ap.add_argument("--out", default="data/ml/round2_v2.npz")
    args = ap.parse_args(argv)
    generate_dataset_v2(
        games=args.games,
        every=args.every,
        workers=args.workers,
        seed=args.seed,
        duration_s=args.duration_s,
        out_path=Path(args.out),
    )


if __name__ == "__main__":
    main()
