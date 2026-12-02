"""ML 模型路径与进程级缓存加载（不在导入时引入 sklearn/joblib）。"""
from __future__ import annotations

import multiprocessing
import os
from pathlib import Path

_CACHE: dict[tuple[str, int], dict] = {}
_TP_LIMITER = None


def goal_model_path() -> Path:
    return Path(os.environ.get("FIGGIE_GOAL_MODEL", "models/ml/goal_gbdt.joblib"))


def goal_v2_model_path() -> Path:
    return Path(os.environ.get("FIGGIE_GOAL_V2_MODEL", "models/ml/goal_gbdt_v2.joblib"))


def val_model_path() -> Path:
    return Path(os.environ.get("FIGGIE_VAL_MODEL", "models/ml/val_gbdt.joblib"))


def load_joblib_cached(path: Path) -> dict:
    """按 (路径, 修改时间) 缓存加载 joblib 模型包，并在子进程里限制 OpenMP/BLAS 为单线程。"""
    global _TP_LIMITER
    in_child = multiprocessing.parent_process() is not None
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1" if in_child else str(os.cpu_count() or 1))
    if in_child:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
    import joblib

    if in_child and _TP_LIMITER is None:
        try:
            from threadpoolctl import threadpool_limits

            _TP_LIMITER = threadpool_limits(limits=1)
        except Exception:
            pass

    p = Path(path)
    key = (str(p.resolve()), p.stat().st_mtime_ns)
    if key not in _CACHE:
        bundle = joblib.load(p)
        _CACHE[key] = bundle
    return _CACHE[key]


def load_goal_model(path: Path | None = None) -> dict:
    """加载 v1 目标花色预测模型（进程级缓存）。"""
    return load_joblib_cached(Path(path) if path is not None else goal_model_path())


def load_goal_v2_model(path: Path | None = None) -> dict:
    """加载 v2 目标花色预测模型（进程级缓存）。"""
    return load_joblib_cached(Path(path) if path is not None else goal_v2_model_path())


def load_val_model(path: Path | None = None) -> dict:
    """加载方案三边际价值回归模型（进程级缓存）。"""
    return load_joblib_cached(Path(path) if path is not None else val_model_path())
