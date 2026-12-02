"""训练 GBDT 目标花色预测模型，并按时间分桶与 BeliefTracker / 纯手牌贝叶斯对比。"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import FEATURE_NAMES, FEATURE_VERSION

BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<0.05", -1.0, 0.05),
    ("~0.25", 0.20, 0.30),
    ("~0.50", 0.45, 0.55),
    ("~0.75", 0.70, 0.80),
    (">=0.95", 0.95, 2.0),
    ("all", -1.0, 2.0),
)


def _normalize_4(p: np.ndarray) -> np.ndarray:
    s = np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    return p / s


def _metrics_4class(probs: np.ndarray, y_oh: np.ndarray) -> tuple[float, float]:
    p = _normalize_4(np.clip(probs, 1e-12, 1.0))
    ll = float(-np.log(np.clip((p * y_oh).sum(axis=1), 1e-12, 1.0)).mean())
    acc = float((p.argmax(axis=1) == y_oh.argmax(axis=1)).mean())
    return ll, acc


def train_goal(
    data_path: Path = Path("data/ml/goal_v1.npz"),
    out_path: Path = Path("models/ml/goal_gbdt.joblib"),
    report_path: Path | None = None,
    max_iter: int = 400,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    t0 = time.perf_counter()
    data = np.load(data_path, allow_pickle=False)
    X: np.ndarray = data["X"]
    y: np.ndarray = data["y"]
    game_id: np.ndarray = data["game_id"]
    t_arr: np.ndarray = data["t"]

    if "feature_version" in data and str(data["feature_version"]) != FEATURE_VERSION:
        raise ValueError(f"feature_version mismatch: {data['feature_version']} != {FEATURE_VERSION}")

    uniq = np.unique(game_id)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_test_games = max(1, int(round(len(uniq) * 0.2))) if len(uniq) >= 2 else 0
    test_games = set(perm[:n_test_games].tolist())
    is_test = np.isin(game_id, list(test_games)) if n_test_games > 0 else np.ones(len(game_id), dtype=bool)
    is_train = ~is_test if n_test_games > 0 and (~is_test).any() else np.ones(len(game_id), dtype=bool)

    X_train, y_train = X[is_train], y[is_train]
    X_test, y_test, t_test = X[is_test], y[is_test], t_arr[is_test]

    early = len(X_train) >= 200
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.08,
        max_leaf_nodes=31,
        early_stopping=early,
        validation_fraction=0.1 if early else 0.1,
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    # 按 4 花色一组评估 4 类 log-loss 和准确率
    raw_gbdt = clf.predict_proba(X_test)[:, 1].reshape(-1, 4)
    idx_tracker = FEATURE_NAMES.index("tracker_goal_s")
    idx_static = FEATURE_NAMES.index("static_goal_s")
    raw_tracker = X_test[:, idx_tracker].reshape(-1, 4)
    raw_static = X_test[:, idx_static].reshape(-1, 4)
    y_oh = y_test.reshape(-1, 4)
    t_grp = t_test.reshape(-1, 4)[:, 0]

    bucket_rows: list[dict] = []
    for name, lo, hi in BUCKETS:
        mask = (t_grp >= lo) & (t_grp < hi)
        if not mask.any():
            continue
        g_ll, g_acc = _metrics_4class(raw_gbdt[mask], y_oh[mask])
        tr_ll, tr_acc = _metrics_4class(raw_tracker[mask], y_oh[mask])
        st_ll, st_acc = _metrics_4class(raw_static[mask], y_oh[mask])
        bucket_rows.append({
            "bucket": name,
            "count": int(mask.sum()),
            "gbdt_logloss": g_ll, "gbdt_acc": g_acc,
            "tracker_logloss": tr_ll, "tracker_acc": tr_acc,
            "static_logloss": st_ll, "static_acc": st_acc,
        })

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_model = out_path.with_suffix(".tmp")
    joblib.dump({"model": clf, "feature_version": FEATURE_VERSION, "features": list(FEATURE_NAMES)}, tmp_model)
    tmp_model.replace(out_path)

    rep_path = Path(report_path) if report_path is not None else out_path.parent / "goal_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "feature_version": FEATURE_VERSION,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_games": int(len(uniq) - len(test_games)),
        "test_games": int(len(test_games)),
        "n_iter": int(clf.n_iter_),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "buckets": bucket_rows,
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print(f"[train_goal] train={len(X_train)} rows, test={len(X_test)} rows, n_iter={clf.n_iter_}, {report['elapsed_s']}s")
        print(f"{'bucket':<8}{'n':>8}  {'GBDT ll/acc':>15}  {'Tracker ll/acc':>15}  {'Static ll/acc':>15}")
        for b in bucket_rows:
            print(
                f"{b['bucket']:<8}{b['count']:>8}  "
                f"{b['gbdt_logloss']:.4f}/{b['gbdt_acc']:.1%}   "
                f"{b['tracker_logloss']:.4f}/{b['tracker_acc']:.1%}   "
                f"{b['static_logloss']:.4f}/{b['static_acc']:.1%}"
            )
        print(f"[train_goal] saved model to {out_path}, report to {rep_path}")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train HistGradientBoosting goal predictor")
    ap.add_argument("--data", default="data/ml/goal_v1.npz")
    ap.add_argument("--out", default="models/ml/goal_gbdt.joblib")
    ap.add_argument("--report", default=None)
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    train_goal(
        data_path=Path(args.data),
        out_path=Path(args.out),
        report_path=Path(args.report) if args.report else None,
        max_iter=args.max_iter,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
