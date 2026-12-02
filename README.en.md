# Figgie Simulator & Bot Arena

[中文](README.md) | **English**

A Python recreation of Jane Street's card-trading game **Figgie**, featuring a tick-based order-book engine, rule-based bots, an exact majority-bonus EV model, GBDT goal-reading and marginal-value pricing models, recurrent PPO/LSTM RL agents, a local Qwen3-1.7B LLM agent, and a web UI for live play, duplicate statistics, and game replay.

## Design Rationale, Findings & Solutions

### Round 1: Engine, Dynamic Bayesian Tracker, and Initial RL

- **Engine (`figgie/engine/`)**: 4- or 5-player 240-second tick loop (250 ms/tick, 960 ticks). Each suit keeps the single best bid and offer; every trade clears all active quotes across all suits. At settlement, each goal card pays \$10 and the remaining pot bonus (\$100 or \$120) is split among the players holding the most goal cards.
- **Dynamic Belief (`figgie/agents/belief.py`)**: `BeliefTracker` combines the exact multivariate hypergeometric likelihood of the starting hand, hard constraints from cards revealed when opponents sell from their initial hands, and order-flow signals (each opponent's highest observed bid and lowest observed offer per suit) to update the posterior over all 12 deck configurations. End-of-game goal accuracy improved from ~39% (hand-only) to ~53%–57%.
- **Initial RL (`rl_ppo` / `rl_lstm`)**: `rl_lstm` upgraded the MLP baseline to recurrent PPO with per-suit sub-actions and auxiliary heads predicting the true deck and opponents' hands. However, in 300-deal duplicate benchmarks `rl_lstm` achieved only `-0.66 ~ +2.96` P&L/game with 1.2–2.0 trades/game, trailing `bayes` (`+13.73` in L1).

### Round 2: Four Key Issues Diagnosed and Resolved

#### 1. Linear Card Valuation Distortion → `ev.py` + `ev_bot`
- **Issue**: `belief.card_values()` valued goal cards at a flat linear price `P(goal) * pot / n_goal` (\$20 or \$25), ignoring the highly nonlinear majority bonus: a marginal card that flips a tie or wins the majority can be worth \$60, whereas an extra card once majority is secured is worth only \$10. This distorted both value bots and LSTM quote anchors / mark-to-market shaping.
- **Solution**: Added `figgie/agents/ev.py`, which groups the 12 decks into 8 `(goal, 8/10-card)` hypotheses and integrates over the multivariate hypergeometric distribution of opponents' unknown goal cards to compute exact marginal buy (`mv_buy`) and sell (`mv_sell`) values. Built `ev_bot` with stale-order cancellation; against strong value bots (`L2: bayes x2, sniper`), `ev_bot` jumped from `bayes`'s `-0.61` to **`+12.25`**.

#### 2. Underutilized Order Flow → `gbdt` (v1 Goal Predictor)
- **Issue**: `BeliefTracker` summed order-flow signals with a single hand-tuned linear weight (`FLOW_WEIGHT=0.05`), missing nonlinear interactions across starting counts, revealed cards, spreads, and time remaining.
- **Solution**: Generated 6,000 mixed-lineup games (3.84M rows × 29 features via `figgie/ml/dataset.py`) and trained a `HistGradientBoostingClassifier` (`figgie/ml/train_goal.py`). Held-out 4-class log-loss dropped from `BeliefTracker`'s `1.1715` (`53.4%` acc) to **`0.9846`** (`58.9%` acc), and `gbdt` ranked #1 across all three fixed lineups (`+18.28 / +14.93 / +12.96`).

#### 3. H2H Bidding Wars (Winner's Curse) & Under-confident Probabilities → Two Upgrade Paths
- **Issue**: In a head-to-head table containing both `ev_bot` and `gbdt`, `gbdt` dropped to `-0.17` and `ev_bot` bled `-10.82`, while `bayes` collected **`+11.61`**. Trade-level inspection showed `ev.py` assumes no further competition after a purchase, causing two EV bots to bid each other up (buy/sell ratio 2.2:1, bids up to \$46) and hand cash to `bayes`. Probability calibration also showed v1's per-suit binary setup lacked visibility into the other two suits (`raw sum std = 0.1749`) and was under-confident at high probabilities.
- **Solution A — Plan 1 + 2 (`gbdt_v2`)**:
  - Built 54 cross-suit and opponent-consensus features (`figgie/ml/features_v2.py`: other-suit flow/bids, relative margins, 2nd-highest bid, per-opponent net flow, and number of chasing bidders) and generated a 5,000-game DAgger dataset (`figgie/ml/dataset_v2.py`, 3.67M rows including noisy exploration and hard EV-vs-EV tables).
  - Trained a 3-class (`non-goal / 8-card goal / 10-card goal`) `HistGradientBoostingClassifier` with temperature scaling (`figgie/ml/train_goal_v2.py`, `temp=1.460`): test log-loss dropped to **`0.9528`** (vs `BeliefTracker` `1.2765` on the same DAgger test split), accuracy reached **`60.6%`** (`62.8%` late-game), and 8-vs-10 goal count accuracy reached **`75%`**.
  - Added competition-aware anti-bidding-war discounting in `figgie/agents/gbdt_v2_bot.py`. In the original H2H table, `gbdt_v2` surged from `-0.17` to **`+9.67`** (#1 at the table), and remained positive (**`+3.45`**) even in a 3-EV-bot brawl (`gbdt_v2, gbdt_val, gbdt, bayes`).
- **Solution B — Plan 3 (`gbdt_val`, Two-Stage Pure GBDT)**:
  - Trained two `HistGradientBoostingRegressor` models on 62 features (`figgie/ml/train_val.py`) to directly predict ex-post marginal buy/sell payoffs (`y_buy / y_sell`), with 3× sample weight on actual trade counterfactuals to explicitly learn adverse selection and bidding wars.
  - Lowered buy/sell MAE across every test slice compared to static EV (actual trades buy MAE `13.15 → 11.95`), achieving the highest `L1` score overall (**`+25.79`**) and **`+10.94`** in the original H2H table.

#### 4. Windows Multi-Process OpenMP Contention & RL Throughput → `rl_lstm2`
- **Issue**: During parallel evaluation of `gbdt`, scikit-learn's OpenMP (`vcomp140.dll`) spawned 16 threads inside each worker process, causing severe contention (30 deals across 12 workers took `86.8s`). Meanwhile, Round-1 single-process LSTM sampling ran at ~650 steps/s.
- **Solution**: Pinned OpenMP/BLAS/loky to 1 thread in child workers (`10×` speedup: `86.8s → 8.8s`). Built `figgie/rl/lstm2/` with a 12-worker `SubprocVecEnv` (~1,400 steps/s), EV marginal action anchors, EV mark-to-market shaping, GBDT goal inputs, and historical-snapshot league self-play. With just 30 minutes of training (~2.89M steps), `rl_lstm2` jumped from `-0.66 ~ +2.96` to **`+17.96 ~ +21.56`**.

### 300-Deal Benchmark Summary (1,200 games per cell, 95% CI)

| Candidate | L1 (`bayes,ls,mm`) | L2 (`bayesx2,sniper`) | L3 (`lstm,bayes,ls`) | Original H2H Table |
|---|---|---|---|---|
| `gbdt_val` (Plan 3) | **+25.79 [+22.9,+28.6]** | +19.99 [+17.6,+22.4] | **+18.12 [+15.2,+21.1]** | **+10.94 [+8.0,+13.9]** |
| `gbdt_v2` (Plan 1+2) | +21.66 [+18.8,+24.5] | **+22.04 [+19.6,+24.5]** | +15.74 [+13.0,+18.5] | **+9.67 [+7.5,+11.8]** |
| `rl_lstm2` (30 min) | +21.56 [+19.0,+24.1] | +19.12 [+16.4,+21.9] | +17.96 [+15.5,+20.4] | - |
| `gbdt` (v1) | +18.28 [+15.7,+20.8] | +14.93 [+12.4,+17.5] | +12.96 [+10.3,+15.6] | -0.17 [-2.8,+2.4] |
| `ev_bot` | +7.60 [+5.2,+10.0] | +12.25 [+9.6,+14.9] | +5.87 [+3.3,+8.4] | -10.82 [-13.3,-8.4] |
| `bayes` | +13.73 [+11.6,+15.9] | -0.61 [-2.2,+1.0] | +8.71 [+6.4,+11.0] | +11.61 (vs `gbdt` v1) |
| `rl_lstm` (Round 1) | +2.96 [+0.7,+5.2] | +1.55 [-0.1,+3.2] | -0.66 [-2.8,+1.5] | -0.61 [-2.4,+1.1] |

> **Takeaway**: Because simulated Figgie games provide noise-free supervision for the hidden deck and terminal payoffs, **supervised GBDT models (goal classification + marginal payoff regression) paired with a lightweight anti-bidding-war decision layer** train in minutes and match or outperform 30-minute multi-process LSTM RL.

## Installation

```powershell
python -m venv .venv --system-site-packages
.venv\Scripts\python -m pip install -e ".[dev]"
```

*(Training/running GBDT models requires `scikit-learn` and `joblib`; RL models require `torch`.)*

## Web UI

```powershell
.venv\Scripts\python -m figgie.server
```

Open http://localhost:8000:

- **Play**: Take a seat against bots or spectate (with optional *Show all hands*). Four bot speeds: Instant / 0.5 s / 1 s / 2 s.
- **Stats**: Run duplicate matches with 95% t-based confidence intervals; browse *My games* and *Past runs*.
- **Replay**: Replay saved batch games (first 50 games per run) or your own live games.

## CLI Batch Stats & Benchmarks

```powershell
.venv\Scripts\python -m figgie.sim.run --agents bayes,market_maker,sniper,long_suit --deals 500
```

`--show` prints trades and settlement for the first game; `--no-save` skips writing to `runs/`.

Run the fixed-lineup + head-to-head benchmark (saved under `runs/bench/`):

```powershell
.venv\Scripts\python -m figgie.sim.bench --candidates ev_bot,gbdt,gbdt_v2,gbdt_val,rl_lstm,rl_lstm2 --deals 300 --seed 12345
```

## Training GBDT Models (`gbdt` / `gbdt_v2` / `gbdt_val`)

v1 goal predictor (`gbdt`):

```powershell
.venv\Scripts\python -m figgie.ml.dataset --games 6000 --every 24 --workers 14 --out data/ml/goal_v1.npz
.venv\Scripts\python -m figgie.ml.train_goal --data data/ml/goal_v1.npz --out models/ml/goal_gbdt.joblib
```

v2 DAgger dataset and upgraded models (`gbdt_v2` 3-class calibrated + anti-bidding-war; `gbdt_val` two-stage marginal value regressor):

```powershell
.venv\Scripts\python -m figgie.ml.dataset_v2 --games 5000 --every 24 --workers 8 --out data/ml/round2_v2.npz
.venv\Scripts\python -m figgie.ml.train_goal_v2 --data data/ml/round2_v2.npz --out models/ml/goal_gbdt_v2.joblib
.venv\Scripts\python -m figgie.ml.train_val --data data/ml/round2_v2.npz --out models/ml/val_gbdt.joblib
```

Once the `.joblib` files exist in `models/ml/`, the corresponding bots appear automatically in the agent registry.

## Training RL Models

```powershell
.venv\Scripts\python -m figgie.rl.train --total-steps 2000000 --num-envs 8
```

Round-1 LSTM (`rl_lstm`):

```powershell
.venv\Scripts\python -m figgie.rl.lstm.train --total-steps 5000000
```

Round-2 LSTM (`rl_lstm2`, EV marginal actions/shaping + multi-process sampling + league self-play):

```powershell
.venv\Scripts\python -m figgie.rl.lstm2.train --goal-source gbdt --total-steps 30000000 --max-hours 2.5
```

## Hugging Face LLM (`qwen_llm`)

```powershell
.venv\Scripts\python -m pip install "transformers>=4.51"
.venv\Scripts\python -m figgie.llm.smoke
```

First run downloads Qwen3-1.7B (~4 GB). CPU inference takes several seconds per decision, so keep batch sizes small.

## Writing Your Own Bot

1. Create a module in `figgie/agents/`, subclass `Agent`, and implement `act(obs) -> list[Action]`.
2. Decorate with `@register("my_bot")` and import it in `figgie/agents/__init__.py`.

You can reuse `BeliefTracker` (`figgie/agents/belief.py`) for real-time Bayesian updates and `from_tracker` (`figgie/agents/ev.py`) for majority-bonus marginal valuations.

## Testing

```powershell
.venv\Scripts\python -m pytest
```
