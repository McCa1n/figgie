import sys

import numpy as np
import pytest

from figgie.agents.gbdt_bot import GBDTAgent
from figgie.agents.registry import make_agent
from figgie.engine.game import Game
from figgie.engine.types import GameConfig
from figgie.ml.dataset import generate_dataset
from figgie.ml.features import FEATURE_NAMES, GoalFeatureState
from figgie.ml.train_goal import train_goal
from tests.helpers import make_obs, start_info


def test_goal_feature_state_shape_and_finite():
    info = start_info(hand=(3, 3, 2, 2))
    st = GoalFeatureState(info.seat, info.hand, info.num_players, info.cfg.pot)
    obs = make_obs(hand=(3, 3, 2, 2))
    st.update(obs)
    rows = st.rows(obs)
    assert rows.shape == (4, len(FEATURE_NAMES))
    assert rows.dtype == np.float32
    assert np.isfinite(rows).all()


def test_gbdt_dataset_train_and_play_smoke(tmp_path):
    ds_path = tmp_path / "goal_smoke.npz"
    model_path = tmp_path / "goal_gbdt.joblib"
    report_path = tmp_path / "goal_report.json"

    generate_dataset(games=2, every=8, workers=1, seed=0, duration_s=8.0, out_path=ds_path, verbose=False)
    assert ds_path.exists()
    rep = train_goal(data_path=ds_path, out_path=model_path, report_path=report_path, max_iter=5, verbose=False)
    assert model_path.exists() and report_path.exists()
    assert rep["train_rows"] > 0 and rep["test_rows"] > 0

    gbdt = GBDTAgent(seed=0, model_path=str(model_path))
    agents = [gbdt] + [make_agent("random", seed=i) for i in range(3)]
    rec = Game(agents, GameConfig(duration_s=8.0), seed=1, names=["gbdt", "r1", "r2", "r3"]).run()
    assert rec.beliefs[0] is not None
    assert sum(rec.beliefs[0]) == pytest.approx(1.0, abs=1e-5)
    assert rec.agent_stats[0]["errors"] == 0


def test_importing_agents_does_not_import_sklearn():
    # 验证注册表导入时不提前加载 sklearn
    code = (
        "import sys, figgie.agents; "
        "assert 'sklearn' not in sys.modules, 'sklearn imported eagerly'"
    )
    assert sys.executable
    import subprocess
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
