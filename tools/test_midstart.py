"""測「從中途開始」：存讀狀態準不準、起點庫有沒有收集、從起點庫開始對不對。

用法：python tools/test_midstart.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import PPO  # noqa: E402

from rl.game_env import RealGameEnv  # noqa: E402

MODEL = r"E:\Cladue_Agent\hammer-climb-rl\checkpoints\game\game2\ckpt_7000000_steps.zip"


def main():
    model = PPO.load(MODEL, device="cpu")
    env = RealGameEnv(port=5740, steps_per_frame=128, episode_seconds=180, mid_start_prob=1.0)
    try:
        # 1) 存讀狀態準不準
        obs, info = env.reset()
        for _ in range(300):
            obs, *_ = env.step(model.predict(obs, deterministic=False)[0])
        saved = env._cmd("SAVESTATE")
        assert saved.startswith("STATE "), saved[:50]
        before = dict(env.last_raw)
        for _ in range(300):
            obs, *_ = env.step(model.predict(obs, deterministic=False)[0])
        moved = dict(env.last_raw)
        obs, info = env.reset(options={"state": saved[6:]})
        after = env.last_raw
        print(f"狀態大小 {len(saved) / 1024:.1f} KB")
        for k in ("body_x", "body_y", "progress", "hinge", "slider"):
            print(f"  {k:9s} 存的時候 {before[k]:8.3f}  亂動後 {moved[k]:8.3f}  讀回來 {after[k]:8.3f}")

        # 2) 從山腳玩幾局，收集起點庫
        env.mid_start_prob = 0.0001      # 讓 _maybe_archive 會動作，但 reset 幾乎都從山腳
        for ep in range(4):
            obs, info = env.reset()
            done = False
            while not done:
                obs, r, te, tr, info = env.step(model.predict(obs, deterministic=False)[0])
                done = te or tr
            cells = {k * 5: len(v) for k, v in sorted(env.archive.items())}
            print(f"山腳第 {ep + 1} 局（{info['start']}）：最遠 {info['best']:.1f} m；起點庫 {cells}")

        # 3) 從起點庫開始
        env.mid_start_prob = 1.0
        if env.archive:
            for ep in range(3):
                obs, info = env.reset()
                start = info["progress"]
                done, n = False, 0
                while not done and n < 900:
                    obs, r, te, tr, info = env.step(model.predict(obs, deterministic=False)[0])
                    n += 1
                    done = te or tr
                print(f"中途第 {ep + 1} 局（{info['start']}）：從 {start:.1f} m 開始，30 秒內最遠 {info['best']:.1f} m，"
                      f"觀察值正常={bool(np.all(np.isfinite(obs)))}")
        else:
            print("起點庫是空的（這幾局都沒超過 40 m），沒辦法測從中途開始")
    finally:
        env.close()


if __name__ == "__main__":
    main()
