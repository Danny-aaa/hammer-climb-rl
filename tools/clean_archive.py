"""清理起點庫：每個存下來的狀態載入一次、不動 1 秒，掉下超過 0.5 公尺的（半空中的狀態）就丟掉。

用法：python tools/clean_archive.py runs/game/game4/archive_*.json --out runs/game/game5/archive.json
（輸入可以多個檔，會合併；輸出的檔再複製成 archive_0.json ~ archive_3.json 給訓練用）
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl.game_env import RealGameEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=5772)
    ap.add_argument("--max-drop", type=float, default=0.5)
    args = ap.parse_args()

    merged = {}
    for f in args.files:
        for k, v in json.loads(Path(f).read_text(encoding="utf-8")).items():
            merged.setdefault(int(k), []).extend(tuple(x) for x in v)
    env = RealGameEnv(port=args.port, steps_per_frame=128, episode_seconds=600)
    kept = {}
    try:
        env.reset()
        for cell in sorted(merged):
            ok = 0
            for p, st in merged[cell]:
                env.reset(options={"state": st})
                y0 = env.last_raw["body_y"]
                for _ in range(30):                 # 1 秒（每秒 30 次決定），不動
                    env.step([0.0, 0.0])
                if y0 - env.last_raw["body_y"] <= args.max_drop:
                    kept.setdefault(cell, []).append((p, st))
                    ok += 1
            print(f"{cell * 5:4d} m：{len(merged[cell])} 個 → 留 {ok} 個", flush=True)
    finally:
        env.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 每格最多留 10 個
    kept = {k: v[:10] for k, v in kept.items()}
    out.write_text(json.dumps({str(k): v for k, v in kept.items()}), encoding="utf-8")
    print("輸出：", out, "，格子：", sorted(k * 5 for k in kept))


if __name__ == "__main__":
    main()
