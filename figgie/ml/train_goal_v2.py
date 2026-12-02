"""方案一训练器：3 类 HistGradientBoostingClassifier（非目标/8张目标/10张目标）+ 温度校准。"""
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

from .features_v2 import FEATURE_NAMES_V2, FEATURE_VERSION_V2

BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<0.05", -1.0, 0.05),
    ("~0.25", 0.20, 0.30),
    ("~0.50", 0.45, 0.55),
    ("~0.75", 0.70, 0.80),
    (">=0.95", 0.95, 2.0),
    ("all", -1.0, 2.0),
)


def _proba_3cols(clf, X: np.ndarray) -> np.ndarray:
    """将 sklearn predict_proba 对齐到固定 3 列 [非目标, 8张目标, 10张目标]。"""
    raw = clf.predict_proba(X)
    out = np.full((len(X), 3), 1e-6, dtype=np.float64)
    for col_idx, cls in enumerate(clf.classes_):
        if int(cls) in (0, 1, 2):
            out[:, int(cls)] = raw[:, col_idx]
    return out


def predict_8groups(clf, X: np.ndarray, temp: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """返回 (probs8, probs4)，其中 probs8 形状为 (N_grp, 8)，顺序为 (s=0..3, ng∈{8,10})。"""
    p3 = _proba_3cols(clf, X).reshape(-1, 4, 3)
    # 8 个假设概率：[p(s=0,8), p(s=0,10), p(s=1,8), ..., p(s=3,10)]
    p8_raw = p3[:, :, 1:3].reshape(-1, 8)
    logits = np.log(np.clip(p8_raw, 1e-6, 1.0)) / max(1e-3, float(temp))
    logits -= logits.max(axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs8 = exp_l / exp_l.sum(axis=1, keepdims=True)
    probs4 = probs8.reshape(-1, 4, 2).sum(axis=2)
    return probs8, probs4


def _metrics_4class(probs: np.ndarray, y_oh: np.ndarray) -> tuple[float, float]:
    s = np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    p = np.clip(probs / s, 1e-12, 1.0)
    ll = float(-np.log(np.clip((p * y_oh).sum(axis=1), 1e-12, 1.0)).mean())
    acc = float((p.argmax(axis=1) == y_oh.argmax(axis=1)).mean())
    return ll, acc


def train_goal_v2(
    data_path: Path = Path("data/ml/round2_v2.npz"),
    out_path: Path = Path("models/ml/goal_gbdt_v2.joblib"),
    report_path: Path | None = None,
    max_iter: int = 800,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    t0 = time.perf_counter()
    data = np.load(data_path, allow_pickle=False)
    X_all: np.ndarray = data["X_goal"]
    y_all: np.ndarray = data["y_goal3"]
    gid_all: np.ndarray = data["game_id"]
    t_all: np.ndarray = data["t"]
    is_trade: np.ndarray = data["is_trade"]

    if "feature_version" in data and str(data["feature_version"]) != FEATURE_VERSION_V2:
        raise ValueError(f"feature_version mismatch: {data['feature_version']} != {FEATURE_VERSION_V2}")

    # 只使用定期采样（is_trade==0），保证每组恰好 4 花色连续排列
    keep = is_trade == 0
    X, y3, gid, t_arr = X_all[keep], y_all[keep], gid_all[keep], t_all[keep]

    uniq = np.unique(gid)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    if len(uniq) >= 10:
        n_test = max(1, int(round(len(uniq) * 0.15)))
        n_cal = max(1, int(round(len(uniq) * 0.10)))
        test_games = set(perm[:n_test].tolist())
        cal_games = set(perm[n_test:n_test + n_cal].tolist())
        train_games = set(perm[n_test + n_cal:].tolist())
    elif len(uniq) >= 2:
        n_test = max(1, int(round(len(uniq) * 0.2)))
        test_games = set(perm[:n_test].tolist())
        cal_games = test_games
        train_games = set(perm[n_test:].tolist())
    else:
        train_games = cal_games = test_games = set(uniq.tolist())

    m_tr = np.isin(gid, list(train_games))
    m_ca = np.isin(gid, list(cal_games))
    m_te = np.isin(gid, list(test_games))

    X_tr, y_tr = X[m_tr], y3[m_tr]
    X_ca, y_ca = X[m_ca], y3[m_ca]
    X_te, y_te, t_te = X[m_te], y3[m_te], t_arr[m_te]

    early = len(X_tr) >= 200
    min_leaf = 40 if len(X_tr) >= 500 else 5
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=min_leaf,
        early_stopping=early,
        validation_fraction=0.1,
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)

    # 温度校准：先算一次概率，再在校准集上快速搜索最小化 4 类 goal log-loss 的温度系数
    y_ca_oh = (y_ca.reshape(-1, 4) > 0).astype(np.float64)
    p3_ca = _proba_3cols(clf, X_ca).reshape(-1, 4, 3)
    p8_ca_raw = p3_ca[:, :, 1:3].reshape(-1, 8)
    log_p8_ca = np.log(np.clip(p8_ca_raw, 1e-6, 1.0))
    best_temp, best_ll = 1.0, float("inf")
    for temp in np.linspace(0.4, 2.0, 81):
        lg = log_p8_ca / float(temp)
        lg -= lg.max(axis=1, keepdims=True)
        ex = np.exp(lg)
        p8_t = ex / ex.sum(axis=1, keepdims=True)
        p4 = p8_t.reshape(-1, 4, 2).sum(axis=2)
        ll, _ = _metrics_4class(p4, y_ca_oh)
        if ll < best_ll:
            best_ll, best_temp = ll, float(temp)

    # 测试集评估
    probs8_te, probs4_te = predict_8groups(clf, X_te, temp=best_temp)
    y3_grp = y_te.reshape(-1, 4)
    y_oh = (y3_grp > 0).astype(np.float64)
    t_grp = t_te.reshape(-1, 4)[:, 0]
    true_goal = y_oh.argmax(axis=1)
    true_is8 = y3_grp[np.arange(len(y3_grp)), true_goal] == 1  # 1 -> 8张, 2 -> 10张

    p_tracker = X_te[:, FEATURE_NAMES_V2.index("tracker_goal_s")].reshape(-1, 4)
    p_static = X_te[:, FEATURE_NAMES_V2.index("static_goal_s")].reshape(-1, 4)

    bucket_rows: list[dict] = []
    for name, lo, hi in BUCKETS:
        mask = (t_grp >= lo) & (t_grp < hi)
        if not mask.any():
            continue
        v2_ll, v2_acc = _metrics_4class(probs4_te[mask], y_oh[mask])
        tr_ll, tr_acc = _metrics_4class(p_tracker[mask], y_oh[mask])
        st_ll, st_acc = _metrics_4class(p_static[mask], y_oh[mask])
        # 条件于真实目标花色，区分 8 张 vs 10 张的准确率
        p8_cond = probs8_te[mask, 2 * true_goal[mask]]
        p10_cond = probs8_te[mask, 2 * true_goal[mask] + 1]
        cnt_acc = float(((p8_cond > p10_cond) == true_is8[mask]).mean())
        bucket_rows.append({
            "bucket": name,
            "count": int(mask.sum()),
            "v2_logloss": v2_ll, "v2_acc": v2_acc,
            "count8v10_acc": cnt_acc,
            "tracker_logloss": tr_ll, "tracker_acc": tr_acc,
            "static_logloss": st_ll, "static_acc": st_acc,
        })

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    joblib.dump(
        {
            "model": clf,
            "temp": best_temp,
            "feature_version": FEATURE_VERSION_V2,
            "features": list(FEATURE_NAMES_V2),
        },
        tmp,
    )
    tmp.replace(out_path)

    rep_path = Path(report_path) if report_path is not None else out_path.parent / "goal_v2_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "feature_version": FEATURE_VERSION_V2,
        "train_rows": int(len(X_tr)),
        "cal_rows": int(len(X_ca)),
        "test_rows": int(len(X_te)),
        "n_iter": int(clf.n_iter_),
        "temp": round(best_temp, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "buckets": bucket_rows,
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"[train_goal_v2] train={len(X_tr)}, cal={len(X_ca)}, test={len(X_te)}, "
            f"n_iter={clf.n_iter_}, temp={best_temp:.3f}, {report['elapsed_s']}s"
        )
        print(f"{'bucket':<8}{'n':>8}  {'v2 ll/acc(8v10)':>21}  {'Tracker ll/acc':>15}  {'Static ll/acc':>15}")
        for b in bucket_rows:
            print(
                f"{b['bucket']:<8}{b['count']:>8}  "
                f"{b['v2_logloss']:.4f}/{b['v2_acc']:.1%}({b['count8v10_acc']:.0%})  "
                f"{b['tracker_logloss']:.4f}/{b['tracker_acc']:.1%}   "
                f"{b['static_logloss']:.4f}/{b['static_acc']:.1%}"
            )
        print(f"[train_goal_v2] saved model to {out_path}, report to {rep_path}")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train GBDT v2 3-class calibrated goal model (Plan 1)")
    ap.add_argument("--data", default="data/ml/round2_v2.npz")
    ap.add_argument("--out", default="models/ml/goal_gbdt_v2.joblib")
    ap.add_argument("--report", default=None)
    ap.add_argument("--max-iter", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    train_goal_v2(
        data_path=Path(args.data),
        out_path=Path(args.out),
        report_path=Path(args.report) if args.report else None,
        max_iter=args.max_iter,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
