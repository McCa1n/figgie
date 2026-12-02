# Figgie 复刻 + Bot 竞技场

Jane Street 纸牌交易游戏 Figgie 的 Python 复刻：节拍引擎、多类规则 bot、EV 边际价值模型、GBDT 读盘/定价模型、PPO/LSTM 强化学习模型、Qwen3-1.7B 模型，以及能上桌、跑统计、看回放的网页（英文界面）。

设计文档：`docs/superpowers/specs/2026-12-01-figgie-design.md`

## 设计思路、迭代问题与解决方法

### 第一轮：引擎复刻、动态贝叶斯与 LSTM RL 初版

- **盘口与引擎（`figgie/engine/`）**：4/5 人 240 秒节拍制（250 ms/拍，共 960 拍），每花色保留最优一档买卖价，成交后清盘；终局每张目标牌付 \$10，剩余底池奖金（\$100 或 \$120）由目标牌最多者平分。
- **动态信念（`figgie/agents/belief.py`）**：`BeliefTracker` 结合开局手牌多元超几何似然、对手卖出暴露牌的硬约束以及报价流（每对手每花色最高买价 / 最低卖价）实时更新 12 种牌堆后验，目标花色终局猜中率从纯手牌的 ~39% 提升到 ~53%–57%。
- **第一轮 RL（`rl_ppo` / `rl_lstm`）**：`rl_lstm` 在 MLP 基础上改为循环 PPO + 牌堆/对手手牌辅助头 + 分花色动作空间。但在 300 副牌评测中，`rl_lstm` 场均 P&L 仅 `-0.66 ~ +2.96`，明显弱于 `bayes`（L1 `+13.73`），且场均仅成交 1.2–2.0 笔。

### 第二轮：定位的 4 个核心问题与解决方法

#### 问题 1：线性单价模型失真 → `ev.py` + `ev_bot`
- **情况**：第一轮 `belief.card_values()` 按固定单价 `P(goal) * pot / n_goal`（目标牌一律 \$20 或 \$25）估值，完全忽略了多数奖金的非线性：争抢多数边界时 1 张牌价值可达 \$60，稳拿多数后再多 1 张只值 \$10。这直接误导了估值型 bot 和 LSTM 的挂单锚点与盯市塑形。
- **解决**：新增 `figgie/agents/ev.py`，在 12 种牌堆合并后的 8 组 `(目标花色, 8/10张)` 后验 × 对手未知目标牌的多元超几何分布上，精确计算持有、多买 1 张（`mv_buy`）和少卖 1 张（`mv_sell`）的终局期望收益；新增 `ev_bot` 并在价值变化时主动撤掉过时挂单。在强估值桌 `L2(bayesx2, sniper)` 中，`ev_bot` 从 `bayes` 的 `-0.61` 跃升至 **`+12.25`**。

#### 问题 2：手调报价流权重信息利用不足 → `gbdt`（v1 读盘模型）
- **情况**：`BeliefTracker` 用手调的 `FLOW_WEIGHT=0.05` 线性叠加报价信号，无法捕捉开局张数、暴露牌、买卖价差与时间进度的非线性交互。
- **解决**：生成 6000 局混合对局（384 万行 × 29 维特征，`figgie/ml/dataset.py`），训练 `HistGradientBoostingClassifier`（`figgie/ml/train_goal.py`）。测试集 4 类 log-loss 从 `BeliefTracker` 的 `1.1715`（准确率 `53.4%`）降至 **`0.9846`**（准确率 **`58.9%`**）；接入 EV 后 `gbdt` 在三套固定阵容全拿第一（`+18.28 / +14.93 / +12.96`）。

#### 问题 3：H2H 竞价战（赢家诅咒）与概率欠置信 → 两条改进路线
- **情况**：在同时包含 `ev_bot` 和 `gbdt` 的 H2H 桌中，`gbdt` 降至 `-0.17`、`ev_bot` 跌至 `-10.82`，反而让 `bayes` 赚走 `+11.61`。拆解成交发现：`ev.py` 假设“买下这张后别人不再抢”，导致两个 EV bot 互相竞价（`gbdt` 买/卖笔数比 2.2:1，最高买到 \$46），把现金送给顺势出货的 `bayes`。同时校准检验显示，v1 按 4 行独立二分类且盲视另两花色，4 行概率和标准差达 `0.1749`，高置信区系统性欠置信。
- **解决 A — 方案一 + 二（`gbdt_v2`）**：
  - 构造 54 维跨花色与对手共识特征（`figgie/ml/features_v2.py`，加入另两花色报价流、优势差、第二高买价、净买入与竞价人数），生成 5000 局含加噪探索与强对抗桌的 DAgger 数据（`figgie/ml/dataset_v2.py`，366.7 万行）。
  - 用 3 类（非目标 / 8 张目标 / 10 张目标）`HistGradientBoostingClassifier` + 温度缩放校准（`figgie/ml/train_goal_v2.py`，`temp=1.460`）：测试集 log-loss 降至 **`0.9528`**（同测试集 Tracker `1.2765`），准确率 **`60.6%`**（末期 `62.8%`），8/10 张区分准确率 **`75%`**。
  - 在 `figgie/agents/gbdt_v2_bot.py` 中加入竞争感知反竞价战折扣（按追买人数与时间进度对多数奖金边际做动态缩放）。原 H2H 桌中 `gbdt_v2` 从 `-0.17` 跃升至全桌第一 **`+9.67`**，3 个 EV bot 同桌混战时仍保持 **`+3.45`**。
- **解决 B — 方案三（`gbdt_val`，两阶段纯 GBDT）**：
  - 直接用 62 维特征 + `HistGradientBoostingRegressor`（`figgie/ml/train_val.py`）拟合终局事后真实边际收益 `y_buy / y_sell`（对真实成交反事实样本给 3× 权重以显式学习逆向选择与竞价战），替代静态公式 `ev.py`。
  - 测试集上买/卖 MAE 全面低于静态 EV（真实成交切片买单 MAE `13.15 → 11.95`）；常规强桌 `L1` 拿下全场最高 **`+25.79`**，原 H2H 桌拿下 **`+10.94`**。

#### 问题 4：Windows 多进程 OpenMP 抢占与 RL 采样吞吐 → `rl_lstm2`
- **情况**：多进程评测 `gbdt` 时，sklearn 的 OpenMP（`vcomp140.dll`）在每个 worker 默认开 16 线程导致核间严重抢占（12 进程跑 30 副牌反倒要 `86.8s`）；同时第一轮单进程 LSTM 采样仅 ~650 steps/s。
- **解决**：在子进程加载模型时统一锁定单线程（`OMP_NUM_THREADS=1`、`LOKY_MAX_CPU_COUNT=1`、`threadpool_limits(1)`），多进程评估提速 **10 倍**（`86.8s → 8.8s`）。在 `figgie/rl/lstm2/` 中加入 12-worker `SubprocVecEnv`（~1400 steps/s）、EV 边际动作锚点、EV 盯市塑形、GBDT 读盘特征与历史快照自博弈联赛；仅训练 30 分钟（~289 万步），`rl_lstm2` 就在三套阵容上从第一轮的 `-0.66 ~ +2.96` 提升至 **`+17.96 ~ +21.56`**。

### 300 副牌统一基准对比（每格 1200 局，95% 置信区间）

| 候选 | L1(`bayes,ls,mm`) | L2(`bayesx2,sniper`) | L3(`lstm,bayes,ls`) | 原 H2H 竞价桌表现 |
|---|---|---|---|---|
| `gbdt_val`（方案三） | **+25.79 [+22.9,+28.6]** | +19.99 [+17.6,+22.4] | **+18.12 [+15.2,+21.1]** | **+10.94 [+8.0,+13.9]** |
| `gbdt_v2`（方案一+二） | +21.66 [+18.8,+24.5] | **+22.04 [+19.6,+24.5]** | +15.74 [+13.0,+18.5] | **+9.67 [+7.5,+11.8]** |
| `rl_lstm2`（30 分钟） | +21.56 [+19.0,+24.1] | +19.12 [+16.4,+21.9] | +17.96 [+15.5,+20.4] | - |
| `gbdt`（v1） | +18.28 [+15.7,+20.8] | +14.93 [+12.4,+17.5] | +12.96 [+10.3,+15.6] | -0.17 [-2.8,+2.4] |
| `ev_bot` | +7.60 [+5.2,+10.0] | +12.25 [+9.6,+14.9] | +5.87 [+3.3,+8.4] | -10.82 [-13.3,-8.4] |
| `bayes` | +13.73 [+11.6,+15.9] | -0.61 [-2.2,+1.0] | +8.71 [+6.4,+11.0] | +11.61（对 `gbdt` v1） |
| `rl_lstm`（第一轮） | +2.96 [+0.7,+5.2] | +1.55 [-0.1,+3.2] | -0.66 [-2.8,+1.5] | -0.61 [-2.4,+1.1] |

> **结论**：在 Figgie 这类“表格状态读盘 + 非线性边际定价”问题中，由于模拟可无噪声获取真实牌堆和终局持牌，**监督学习 GBDT（读盘分类 + 边际收益回归）搭配轻量级反竞价决策层**，用几分钟训练就能稳定达到并超越数十分钟多进程 PPO/LSTM RL 的表现。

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
