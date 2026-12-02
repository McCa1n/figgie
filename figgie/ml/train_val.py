"""方案三训练器：用 HistGradientBoostingRegressor 直接预测买入/卖出 1 张牌的事后边际收益。"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .features_v2 import VAL_FEATURE_NAMES, VAL_FEATURE_VERSION


def _mae_rmse(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    diff = pred - target
    return float(np.abs(diff).mean()), float(np.sqrt(np.mean(diff ** 2)))


def train_val(
    data_path: Path = Path("data/ml/round2_v2.npz"),
    out_path: Path = Path("models/ml/val_gbdt.joblib"),
    report_path: Path | None = None,
    max_iter: int = 500,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    t0 = time.perf_counter()
    data = np.load(data_path, allow_pickle=False)
    X: np.ndarray = data["X_val"]
    y_buy: np.ndarray = data["y_buy"]
    y_sell: np.ndarray = data["y_sell"]
    gid: np.ndarray = data["game_id"]
    t_arr: np.ndarray = data["t"]
    is_trade: np.ndarray = data["is_trade"]

    if "val_feature_version" in data and str(data["val_feature_version"]) != VAL_FEATURE_VERSION:
        raise ValueError(f"val_feature_version mismatch: {data['val_feature_version']} != {VAL_FEATURE_VERSION}")

    uniq = np.unique(gid)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_test = max(1, int(round(len(uniq) * 0.2))) if len(uniq) >= 2 else 0
    test_games = set(perm[:n_test].tolist())
    is_test = np.isin(gid, list(test_games)) if n_test > 0 else np.ones(len(gid), dtype=bool)
    is_train = ~is_test if n_test > 0 and (~is_test).any() else np.ones(len(gid), dtype=bool)

    X_tr, X_te = X[is_train], X[is_test]
    yb_tr, yb_te = y_buy[is_train], y_buy[is_test]
    ys_tr, ys_te = y_sell[is_train], y_sell[is_test]
    tr_w = np.where(is_trade[is_train] == 1, 3.0, 1.0)

    early = len(X_tr) >= 200
    min_leaf = 50 if len(X_tr) >= 500 else 5
    reg_buy = HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=min_leaf,
        early_stopping=early,
        validation_fraction=0.1,
        random_state=seed,
    )
    reg_sell = HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=min_leaf,
        early_stopping=early,
        validation_fraction=0.1,
        random_state=seed + 1,
    )
    reg_buy.fit(X_tr, yb_tr, sample_weight=tr_w)
    reg_sell.fit(X_tr, ys_tr, sample_weight=tr_w)

    pred_b = np.clip(reg_buy.predict(X_te), 0.0, 100.0)
    pred_s = np.clip(reg_sell.predict(X_te), 0.0, 100.0)
    ev_b = X_te[:, VAL_FEATURE_NAMES.index("ev_mv_buy_s")]
    ev_s = X_te[:, VAL_FEATURE_NAMES.index("ev_mv_sell_s")]

    tr_te = is_trade[is_test]
    t_te = t_arr[is_test]
    slices = [
        ("all", np.ones(len(X_te), dtype=bool)),
        ("trades", tr_te == 1),
        ("t<0.25", (tr_te == 0) & (t_te < 0.25)),
        ("0.25-0.75", (tr_te == 0) & (t_te >= 0.25) & (t_te < 0.75)),
        ("t>=0.75", (tr_te == 0) & (t_te >= 0.75)),
    ]
    rows: list[dict] = []
    for name, m in slices:
        if not m.any():
            continue
        gb_mae, gb_rmse = _mae_rmse(pred_b[m], yb_te[m])
        eb_mae, eb_rmse = _mae_rmse(ev_b[m], yb_te[m])
        gs_mae, gs_rmse = _mae_rmse(pred_s[m], ys_te[m])
        es_mae, es_rmse = _mae_rmse(ev_s[m], ys_te[m])
        rows.append({
            "slice": name,
            "n": int(m.sum()),
            "gbdt_buy_mae": gb_mae, "gbdt_buy_rmse": gb_rmse,
            "ev_buy_mae": eb_mae, "ev_buy_rmse": eb_rmse,
            "gbdt_sell_mae": gs_mae, "gbdt_sell_rmse": gs_rmse,
            "ev_sell_mae": es_mae, "ev_sell_rmse": es_rmse,
        })

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    joblib.dump(
        {
            "model_buy": reg_buy,
            "model_sell": reg_sell,
            "feature_version": VAL_FEATURE_VERSION,
            "features": list(VAL_FEATURE_NAMES),
        },
        tmp,
    )
    tmp.replace(out_path)

    rep_path = Path(report_path) if report_path is not None else out_path.parent / "val_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "feature_version": VAL_FEATURE_VERSION,
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "n_iter_buy": int(reg_buy.n_iter_),
        "n_iter_sell": int(reg_sell.n_iter_),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "slices": rows,
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"[train_val] train={len(X_tr)}, test={len(X_te)}, "
            f"iters=({reg_buy.n_iter_},{reg_sell.n_iter_}), {report['elapsed_s']}s"
        )
        print(f"{'slice':<11}{'n':>8}  {'buy MAE(GBDT/EV)':>18}  {'sell MAE(GBDT/EV)':>18}")
        for r in rows:
            print(
                f"{r['slice']:<11}{r['n']:>8}  "
                f"{r['gbdt_buy_mae']:>6.2f} / {r['ev_buy_mae']:<6.2f}    "
                f"{r['gbdt_sell_mae']:>6.2f} / {r['ev_sell_mae']:<6.2f}"
            )
        print(f"[train_val] saved model to {out_path}, report to {rep_path}")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train GBDT marginal value regressors (Plan 3)")
    ap.add_argument("--data", default="data/ml/round2_v2.npz")
    ap.add_argument("--out", default="models/ml/val_gbdt.joblib")
    ap.add_argument("--report", default=None)
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    train_val(
        data_path=Path(args.data),
        out_path=Path(args.out),
        report_path=Path(args.report) if args.report else None,
        max_iter=args.max_iter,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
