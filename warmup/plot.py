"""把 TensorBoard 紀錄畫成靜態圖，放進 docs/img/ 給學習筆記用。

用法：python warmup/plot.py
每張圖左右兩格：左邊橫軸是「經驗步數」（學得有效率嗎），右邊是「真實秒數」（跑得快嗎）。
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "warmup"
OUT = ROOT / "docs" / "img"

# 固定的類別色順序（藍、橘），文字用中性墨色
SERIES = ["#257de0", "#f47230"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "sans-serif"],
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": "white",
})


def load(run_prefix):
    """找出名稱開頭是 run_prefix 的最新一次紀錄，回傳 (步數, 經過秒數, 平均獎勵, summary)。"""
    dirs = sorted(RUNS.glob(run_prefix + "_*"), key=lambda d: d.stat().st_mtime)
    if not dirs:
        return None
    d = dirs[-1]
    ea = EventAccumulator(str(d)).Reload()
    ev = ea.Scalars("rollout/ep_rew_mean")
    t0 = ev[0].wall_time
    steps = [e.step for e in ev]
    secs = [e.wall_time - t0 for e in ev]
    vals = [e.value for e in ev]
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    return steps, secs, vals, summary


def figure(title, runs, labels, ylabel, filename, goal=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    ends = {0: [], 1: []}  # 每一格已放的標籤終點，用來避免文字疊在一起
    for i, (prefix, label) in enumerate(zip(runs, labels)):
        r = load(prefix)
        if r is None:
            continue
        steps, secs, vals, s = r
        full = f"{label}（{s['train_seconds']:.0f} 秒）"
        for k, (ax, xs) in enumerate(((axes[0], steps), (axes[1], secs))):
            ax.plot(xs, vals, color=SERIES[i], linewidth=2, label=full)
            x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
            y_span = ax.get_ylim()[1] - ax.get_ylim()[0]
            close = any(abs(xs[-1] - x) < 0.1 * x_span and abs(vals[-1] - y) < 0.05 * y_span
                        for x, y in ends[k])
            ends[k].append((xs[-1], vals[-1]))
            ax.annotate(label, (xs[-1], vals[-1]), xytext=(6, -14 if close else 0),
                        textcoords="offset points", color=INK, fontsize=9, va="center")
    for ax, xl in ((axes[0], "AI 累積的經驗（環境步數）"), (axes[1], "真實經過時間（秒）")):
        ax.set_xlabel(xl)
        if goal is not None:
            ax.axhline(goal, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate("滿分", (0, goal), xytext=(2, -12), textcoords="offset points", color=INK2, fontsize=9)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, loc="lower right", labelcolor=INK)
    fig.suptitle(title, color=INK, fontsize=13, x=0.02, ha="left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / filename, dpi=130)
    print("已輸出", OUT / filename)


if __name__ == "__main__":
    figure("CartPole：同一個 PPO，網路放 CPU 還是 GPU",
           ["cartpole_ppo_cpu_s0", "cartpole_ppo_cuda_s0"], ["CPU", "GPU"],
           "每局平均分數", "02-cartpole-cpu-vs-gpu.png", goal=500)
    figure("Pendulum：PPO 對 SAC（都用 CPU）",
           ["pendulum_ppo_cpu_s0", "pendulum_sac_cpu_s0"], ["PPO", "SAC"],
           "每局平均分數（越接近 0 越好）", "02-pendulum-ppo-vs-sac.png")
