"""讓訓練好的模型玩一局，存成 GIF，看看它實際怎麼動。

用法：python warmup/watch.py cartpole_ppo_cpu_s0 CartPole-v1
GIF 存在 recordings/warmup/（不推上 GitHub）。
"""

import sys
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
from stable_baselines3 import PPO, SAC

ROOT = Path(__file__).resolve().parent.parent


def main():
    name, env_id = sys.argv[1], sys.argv[2]
    algo = SAC if "_sac_" in name else PPO
    model = algo.load(ROOT / "checkpoints" / "warmup" / f"{name}.zip", device="cpu")
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=123)
    frames, total, done = [], 0.0, False
    while not done:
        frames.append(env.render())
        action, _ = model.predict(obs, deterministic=True)
        obs, r, terminated, truncated, _ = env.step(action)
        total += float(r)
        done = terminated or truncated
    out = ROOT / "recordings" / "warmup" / f"{name}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    # 每 2 格取 1 格，GIF 小一點
    imageio.mimsave(out, frames[::2], duration=1000 / 25, loop=0)
    print(f"這局得分 {total:.1f}，共 {len(frames)} 步，GIF：{out}")


if __name__ == "__main__":
    main()
