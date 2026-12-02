# Figgie 复刻 + Bot 竞技场

Jane Street 纸牌交易游戏 Figgie 的 Python 复刻：节拍引擎、5 个规则 bot、自研 PPO 强化学习模型、Hugging Face 上的 Qwen3-1.7B 模型，以及能上桌、跑统计、看回放的网页（英文界面）。

设计文档：`docs/superpowers/specs/2026-12-01-figgie-design.md`

## 安装

```powershell
python -m venv .venv --system-site-packages
.venv\Scripts\python -m pip install -e ".[dev]"
```

## 网页

```powershell
.venv\Scripts\python -m figgie.server
```

打开 http://localhost:8000：

- **Play**：坐一个席位和 bot 打，或者观战（可勾选 Show all hands）。Bot speed 有四档：Instant / 0.5 s / 1 s / 2 s。
- **Stats**：选阵容和牌副数跑复式统计，结果带 95% 置信区间；下面是 My games（你的战绩）和 Past runs。
- **Replay**：回放统计里保存的对局（每次运行存前 50 局）或你自己打过的局。

## 命令行批量统计与基准评测

```powershell
.venv\Scripts\python -m figgie.sim.run --agents bayes,market_maker,sniper,long_suit --deals 500
```

`--show` 打印第一局的成交和结算，`--no-save` 不写入 `runs/`。

固定阵容与同桌对抗基准评测（结果存到 `runs/bench/`）：

```powershell
.venv\Scripts\python -m figgie.sim.bench --candidates ev_bot,gbdt,rl_lstm,rl_lstm2 --deals 300 --seed 12345
```

- `ev_bot`：基于 `figgie/agents/ev.py` 多数奖金边际价值模型交易，并及时撤掉过时挂单。

## 训练 GBDT 读盘与价值模型（gbdt / gbdt_v2 / gbdt_val）

v1 读盘模型（`gbdt`）：

```powershell
.venv\Scripts\python -m figgie.ml.dataset --games 6000 --every 24 --workers 14 --out data/ml/goal_v1.npz
.venv\Scripts\python -m figgie.ml.train_goal --data data/ml/goal_v1.npz --out models/ml/goal_gbdt.joblib
```

v2 DAgger 数据集与进阶模型（`gbdt_v2` 3 类校准读盘 + 反竞价战交易层；`gbdt_val` 两阶段事后边际收益回归）：

```powershell
.venv\Scripts\python -m figgie.ml.dataset_v2 --games 5000 --every 24 --workers 8 --out data/ml/round2_v2.npz
.venv\Scripts\python -m figgie.ml.train_goal_v2 --data data/ml/round2_v2.npz --out models/ml/goal_gbdt_v2.joblib
.venv\Scripts\python -m figgie.ml.train_val --data data/ml/round2_v2.npz --out models/ml/val_gbdt.joblib
```

模型分别存到 `models/ml/goal_gbdt.joblib`、`models/ml/goal_gbdt_v2.joblib`、`models/ml/val_gbdt.joblib` 后，对应的 `gbdt`、`gbdt_v2`、`gbdt_val` 会出现在可选 agent 里。

## 训练 RL 模型

```powershell
.venv\Scripts\python -m figgie.rl.train --total-steps 2000000 --num-envs 8
```

模型存到 `models/rl/ppo.pt` 后，`rl_ppo` 会出现在可选 agent 里。`--shaping` 打开按估值变化的奖励塑形。

训练第一轮 LSTM 模型（`rl_lstm`）：

```powershell
.venv\Scripts\python -m figgie.rl.lstm.train --total-steps 5000000
```

训练第二轮 LSTM v2 模型（`rl_lstm2`，支持 EV 边际价值、多进程采样与自博弈联赛）：

```powershell
.venv\Scripts\python -m figgie.rl.lstm2.train --goal-source gbdt --total-steps 30000000 --max-hours 2.5
```

模型存到 `models/rl/lstm2.pt` 后，`rl_lstm2` 会出现在可选 agent 里。

## Hugging Face 模型（qwen_llm）

```powershell
.venv\Scripts\python -m pip install "transformers>=4.51"
.venv\Scripts\python -m figgie.llm.smoke
```

首次运行会下载 Qwen3-1.7B（约 4 GB）。它在 CPU 上每次决策要几秒，批量统计时建议只跑几副牌。

## 写自己的 bot

1. 在 `figgie/agents/` 新建文件，继承 `Agent`，实现 `act(obs) -> list[Action]`。
2. 用 `@register("my_bot")` 注册，并在 `figgie/agents/__init__.py` 里导入这个模块。

想让 bot 随对局更新判断，可以用 `figgie/agents/belief.py` 里的 `BeliefTracker`：每拍调用 `tracker.update(obs.events)`，再读 `goal_probs()` / `card_values()`。`bayes_static` 是不更新信念的旧版 bayes，方便对比。

`obs` 只包含你这个席位能看到的信息：自己的手牌、各花色最优买卖价、所有公开事件、每人现金和张数。可以参考 `bayes.py` 和 `value_base.py`。

## 测试

```powershell
.venv\Scripts\python -m pytest
```
