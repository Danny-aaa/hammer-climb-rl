"""單一遊戲的連線測試：開遊戲 → 連線 → 重置 → 隨機亂動 → 量速度 → 再重置看有沒有回到起點。

用法：python tools/test_game_env.py [--seconds 30] [--scale 16]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl.game_env import RealGameEnv, restore_unity_prefs, snapshot_unity_prefs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30, help="隨機亂動多少遊戲秒")
    ap.add_argument("--scale", type=float, default=16)
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()

    prefs = snapshot_unity_prefs()
    env = RealGameEnv(port=args.port, time_scale=args.scale, episode_seconds=args.seconds)
    try:
        t0 = time.time()
        obs, info = env.reset(seed=0)
        print(f"連線＋第一次 reset 花了 {time.time() - t0:.1f} 秒")
        print("INFO:", env.info_line)
        print("起點：", {k: round(float(v), 3) for k, v in env.last_raw.items()})
        print("觀察值 shape", obs.shape, "範圍", float(obs.min()), "~", float(obs.max()))
        start = dict(env.last_raw)

        rng = np.random.default_rng(0)
        n, total = 0, 0.0
        t1 = time.time()
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, size=2))
            total += r
            n += 1
            done = term or trunc
            if n % 300 == 0:
                print(f"  {info['time']:6.1f}s 進度 {info['progress']:7.2f} 最高 {info['best']:7.2f} "
                      f"高度 {info['height']:6.2f} 摔 {info['falls']}  ray 最短 {float(obs[16:].min()):.2f}")
        dt = time.time() - t1
        print(f"隨機亂動 {n} 次決定，真實 {dt:.1f} 秒 → 每秒 {n / dt:.0f} 次決定，"
              f"實際加速 {info['time'] / dt:.1f} 倍，總獎勵 {total:.2f}")

        obs, info = env.reset()
        diff = {k: round(float(env.last_raw[k] - start[k]), 4) for k in ("body_x", "body_y", "progress", "hinge", "slider")}
        print("第二次 reset 和起點的差距：", diff)
    finally:
        env.close()
        time.sleep(3)
        restore_unity_prefs(prefs)
        print("已還原 Unity 設定（解析度等）")


if __name__ == "__main__":
    main()
