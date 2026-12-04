"""練習場的快速檢查：介面合不合規、亂動會不會爆、跑多快。

用法：python -m sandbox.smoke_test
"""

import time

import numpy as np
from stable_baselines3.common.env_checker import check_env

from .env import HammerClimbEnv
from .levels import LEVELS


def main():
    env = HammerClimbEnv(level=0)
    check_env(env, warn=True)
    print("check_env 通過：觀察", env.observation_space.shape, "動作", env.action_space.shape)

    # 每一關用隨機動作跑一局，看高度、摔落次數、數值有沒有爆掉
    rng = np.random.default_rng(0)
    for i, lv in enumerate(LEVELS):
        env = HammerClimbEnv(level=i)
        obs, info = env.reset(seed=i)
        total, steps, done = 0.0, 0, False
        t0 = time.perf_counter()
        while not done:
            obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, size=2))
            assert np.all(np.isfinite(obs)), f"{lv.name} 觀察值出現 NaN/inf"
            total += r
            steps += 1
            done = term or trunc
        dt = time.perf_counter() - t0
        print(f"{lv.name:12s} 隨機亂動：{steps:5d} 次決定，總獎勵 {total:7.2f}，最高 {info['best']:.2f} m，"
              f"摔 {info['falls']} 次，過關={info['reached_goal']}，速度 {steps / dt:6.0f} 決定/秒")


if __name__ == "__main__":
    main()
