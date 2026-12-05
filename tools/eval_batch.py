"""批次成績測試：一個遊戲、好幾個模型、每個跑 N 局，每局結果寫一行 JSON。

用法：
    python tools/eval_batch.py --port 5720 --mode fast --episodes 30 --out runs/eval/fast.jsonl 模型1.zip 模型2.zip
    python tools/eval_batch.py --port 5721 --mode realtime --episodes 10 --out runs/eval/rt.jsonl 模型.zip

mode：fast = 跟訓練一樣（每格畫面 128 個物理步）；realtime = 正常速度（驗收用）。
動作預設帶隨機（跟訓練時一樣）；--deterministic 改成確定性。
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import PPO  # noqa: E402

from rl.game_env import RealGameEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--mode", choices=["fast", "realtime"], default="fast")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--obs-mode", choices=["rays", "map"], default="rays")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    spf = 128 if args.mode == "fast" else 0
    env = RealGameEnv(port=args.port, steps_per_frame=spf, time_scale=1.0, episode_seconds=args.seconds,
                      obs_mode=args.obs_mode)
    try:
        for mp in args.models:
            model = PPO.load(mp, device="cpu")
            for ep in range(args.episodes):
                obs, info = env.reset()
                done, t0 = False, time.time()
                reach49 = reach88 = None
                while not done:
                    act, _ = model.predict(obs, deterministic=args.deterministic)
                    obs, r, te, tr, info = env.step(act)
                    done = te or tr
                    if reach49 is None and info["best"] >= 48.5:
                        reach49 = round(info["time"], 1)
                    if reach88 is None and info["best"] >= 88.0:
                        reach88 = round(info["time"], 1)
                row = dict(model=mp, mode=args.mode, deterministic=args.deterministic, ep=ep,
                           best=round(info["best"], 2), falls=info["falls"], t49=reach49, t88=reach88,
                           real_seconds=round(time.time() - t0, 1))
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{args.mode}] {Path(mp).parent.name}/{Path(mp).stem} 第 {ep + 1} 局：最遠 {row['best']:.1f} m", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
