"""檢查小地圖觀察值：在山腳、樹旁邊、牆腳各印一張文字地圖（# 是地形，@ 是身體，o 是鎚頭）。

用法：python tools/test_map_obs.py
"""

import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl.game_env import RealGameEnv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def show(env, title):
    raw = env.last_raw
    obs = env._obs(raw, env._last_rays)
    n = env.map_n
    grid = obs[32:32 + n * n].reshape(n, n)
    tip = obs[32 + n * n:]
    cell = env.map_cell
    print(f"== {title}：路線進度 {raw['progress']:.1f} m，觀察值 {obs.shape[0]} 個，鎚頭探測線 {np.round(tip, 2).tolist()}")
    tr = int(n / 2 - raw["tip_dy"] / cell)
    tc = int(n / 2 + raw["tip_dx"] / cell)
    for r in range(n):
        row = ""
        for c in range(n):
            if r in (n // 2 - 1, n // 2) and c in (n // 2 - 1, n // 2):
                row += "@"
            elif r == tr and c == tc:
                row += "o"
            else:
                row += "#" if grid[r, c] > 0.5 else "."
        print("   " + row)


def main():
    env = RealGameEnv(port=5770, steps_per_frame=128, episode_seconds=60, obs_mode="map")
    orig_parse = env._parse

    def parse(line):
        raw, rays = orig_parse(line)
        env._last_rays = rays
        return raw, rays
    env._parse = parse
    try:
        env.reset()
        print(env.info_line)
        show(env, "山腳")
        arch = json.loads((ROOT / "runs" / "game" / "game3" / "archive_0.json").read_text(encoding="utf-8"))
        for meters in (45, 85):
            cell = str(meters // 5)
            if cell in arch:
                env.reset(options={"state": random.choice(arch[cell])[1]})
                show(env, f"起點庫 {meters} m")
        obs, r, te, tr, info = env.step([0.5, 0.2])
        print("step 正常，觀察值有限：", bool(np.all(np.isfinite(obs))), "獎勵", round(r, 4))
    finally:
        env.close()


if __name__ == "__main__":
    main()
