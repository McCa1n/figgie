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

## 命令行批量统计

```powershell
.venv\Scripts\python -m figgie.sim.run --agents bayes,market_maker,sniper,long_suit --deals 500
```

`--show` 打印第一局的成交和结算，`--no-save` 不写入 `runs/`。

## 训练 RL 模型

```powershell
.venv\Scripts\python -m figgie.rl.train --total-steps 2000000 --num-envs 8
```

模型存到 `models/rl/ppo.pt` 后，`rl_ppo` 会出现在可选 agent 里。`--shaping` 打开按估值变化的奖励塑形。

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
