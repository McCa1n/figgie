import subprocess
import sys

import numpy as np
import pytest

from figgie.agents.gbdt_v2_bot import GBDTv2Agent
from figgie.agents.gbdt_val_bot import GBDTValAgent
from figgie.agents.registry import make_agent
from figgie.engine.deck import DeckConfig
from figgie.engine.game import Game
from figgie.engine.types import GameConfig, Suit
from figgie.ml.dataset_v2 import ex_post_marginal, generate_dataset_v2
from figgie.ml.features_v2 import (
    FEATURE_NAMES_V2,
    VAL_FEATURE_NAMES,
    GoalFeatureStateV2,
    build_val_rows,
)
from figgie.ml.train_goal_v2 import train_goal_v2
from figgie.ml.train_val import train_val
from figgie.agents.ev import from_tracker
from tests.helpers import make_obs, start_info

S, C, H, D = Suit


def test_ex_post_marginal_exact_values():
    deck = DeckConfig(long_suit=D, short_suit=S)  # goal = H, counts[H] = 10 -> bonus = 100
    assert deck.goal == H

    # 非目标花色固定为 0
    hands = [[2, 2, 4, 2], [2, 2, 4, 2], [2, 2, 2, 4], [4, 4, 0, 2]]
    assert ex_post_marginal(deck, hands, seat=0, suit=S) == (0.0, 0.0)

    # 定期采样（非成交）：seat0 有 4 张，seat1 有 4 张，seat2 有 2 张，seat3 有 0 张
    yb, ys = ex_post_marginal(deck, hands, seat=0, suit=H)
    # 买入 1 张不管从 seat1 还是 seat2 买，都从平分(50)变成独得(100) + $10 = +60
    assert yb == pytest.approx(60.0)
    # 卖出 1 张给任一对手，都失去平分(50) + $10 = 60
    assert ys == pytest.approx(60.0)

    # 真实买单成交反事实：seat0 刚从 seat1 买走 1 张形成 [5, 3, 2, 0]
    hands_after_buy = [[2, 2, 5, 1], [2, 2, 3, 3], [2, 2, 2, 4], [4, 4, 0, 2]]
    yb_tr, _ = ex_post_marginal(deck, hands_after_buy, seat=0, suit=H, counterparty=1, trade_side="buy")
    _, ys_tr = ex_post_marginal(deck, hands_after_buy, seat=1, suit=H, counterparty=0, trade_side="sell")
    assert yb_tr == pytest.approx(60.0)
    assert ys_tr == pytest.approx(60.0)


def test_features_v2_and_val_rows_shapes():
    info = start_info(hand=(3, 3, 2, 2))
    st = GoalFeatureStateV2(info.seat, info.hand, info.num_players, info.cfg.pot)
    obs = make_obs(hand=(3, 3, 2, 2))
    st.update(obs)
    gr = st.rows(obs)
    assert gr.shape == (4, len(FEATURE_NAMES_V2)) and len(FEATURE_NAMES_V2) == 54
    assert gr.dtype == np.float32 and np.isfinite(gr).all()

    ev = from_tracker(st.tracker, obs)
    vr = build_val_rows(gr, ev, obs)
    assert vr.shape == (4, len(VAL_FEATURE_NAMES)) and len(VAL_FEATURE_NAMES) == 62
    assert vr.dtype == np.float32 and np.isfinite(vr).all()


def test_round2_ml_smoke_train_and_play(tmp_path):
    ds = tmp_path / "round2_smoke.npz"
    generate_dataset_v2(
        games=4, every=8, workers=1, seed=0, duration_s=8.0, out_path=ds, goal_model=tmp_path / "none.joblib", verbose=False
    )
    assert ds.exists()

    val_model = tmp_path / "val.joblib"
    rep_val = train_val(
        data_path=ds, out_path=val_model, report_path=tmp_path / "val_rep.json", max_iter=5, verbose=False
    )
    assert val_model.exists() and rep_val["train_rows"] > 0

    g2_model = tmp_path / "goal_v2.joblib"
    rep_g2 = train_goal_v2(
        data_path=ds, out_path=g2_model, report_path=tmp_path / "g2_rep.json", max_iter=5, verbose=False
    )
    assert g2_model.exists() and rep_g2["train_rows"] > 0

    a_val = GBDTValAgent(seed=0, val_model_path=str(val_model), goal_model_path_arg=str(tmp_path / "none.joblib"))
    a_v2 = GBDTv2Agent(seed=1, model_path=str(g2_model))
    agents = [a_val, a_v2, make_agent("bayes", seed=2), make_agent("random", seed=3)]
    rec = Game(agents, GameConfig(duration_s=8.0), seed=5, names=["gbdt_val", "gbdt_v2", "bayes", "random"]).run()
    assert rec.beliefs[0] is not None and sum(rec.beliefs[0]) == pytest.approx(1.0, abs=1e-5)
    assert rec.beliefs[1] is not None and sum(rec.beliefs[1]) == pytest.approx(1.0, abs=1e-5)
    assert rec.agent_stats[0]["errors"] == 0 and rec.agent_stats[1]["errors"] == 0


def test_importing_agents_still_lazy_for_sklearn():
    code = "import sys, figgie.agents; assert 'sklearn' not in sys.modules"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
