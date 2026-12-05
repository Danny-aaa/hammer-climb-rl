"""整理 eval_batch.py 的結果：每個（模型, 模式）的平均最遠、中位數、到大石頭／牆腳的比例，並畫圖。

用法：python tools/eval_summary.py runs/eval/fast.jsonl runs/eval/realtime.jsonl --png docs/img/xx.png
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def short(mp):
    p = Path(mp)
    step = p.stem.replace("ckpt_", "").replace("_steps", "")
    if step.isdigit():
        step = f"{int(step) / 1e4:,.0f} 萬步"
    return f"{p.parent.name} {step}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--png", default=None)
    args = ap.parse_args()

    groups = defaultdict(list)
    for f in args.files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            groups[(r["model"], r["mode"])].append(r)

    rows = []
    for (m, mode), rs in groups.items():
        b = np.array([r["best"] for r in rs])
        rows.append(dict(model=m, name=short(m), mode=mode, n=len(rs), mean=b.mean(), median=float(np.median(b)),
                         p49=float((b >= 48.5).mean()), p88=float((b >= 88).mean()), max=b.max(),
                         falls=float(np.mean([r["falls"] for r in rs]))))
    rows.sort(key=lambda r: (r["name"], r["mode"]))
    print(f"{'模型':<22}{'模式':<10}{'局數':>4}{'平均':>8}{'中位數':>8}{'≥49m':>7}{'≥88m':>7}{'最遠':>8}{'摔':>6}")
    for r in rows:
        print(f"{r['name']:<22}{r['mode']:<10}{r['n']:>4}{r['mean']:>8.1f}{r['median']:>8.1f}"
              f"{r['p49']:>7.0%}{r['p88']:>7.0%}{r['max']:>8.1f}{r['falls']:>6.1f}")

    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": ["Microsoft JhengHei"], "axes.unicode_minus": False,
                             "axes.spines.top": False, "axes.spines.right": False})
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        labels = [f"{r['name']}\n{'快轉' if r['mode'] == 'fast' else '正常速度'}（{r['n']} 局）" for r in rows]
        y = np.arange(len(rows))
        colors = ["#257de0" if r["mode"] == "fast" else "#f47230" for r in rows]
        for ax, key, title in ((axes[0], "p49", "到大石頭頂（49 m 以上）的比例"), (axes[1], "p88", "到牆腳（88 m 以上）的比例")):
            ax.barh(y, [r[key] for r in rows], color=colors, height=0.6)
            for yi, r in zip(y, rows):
                ax.text(r[key] + 0.01, yi, f"{r[key]:.0%}", va="center", fontsize=9, color="#191919")
            ax.set_xlim(0, 1.1)
            ax.set_title(title, loc="left", fontsize=11)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        axes[0].set_yticks(y, labels, fontsize=9)
        axes[0].invert_yaxis()
        fig.tight_layout()
        Path(args.png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.png, dpi=120)
        print("圖：", args.png)


if __name__ == "__main__":
    main()
