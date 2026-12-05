"""九宮格影片：同一個模型玩很多局，挑出 n 局「過關」的排成格子同步播放。

用法：
    python -m rl.grid_video checkpoints/sandbox/curriculum1/passed_L5.zip --level 5

每局的起點和鎚子方向有一點隨機，所以每格的過程都不一樣。
先過關的格子會停在最後一格，標上用了幾秒。輸出到 recordings/（不推上 GitHub）。
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # 不開視窗，直接在記憶體裡畫

import numpy as np
import pygame
from stable_baselines3 import PPO

from rl.video import save_mp4
from sandbox.env import HammerClimbEnv
from sandbox.levels import LEVELS
from sandbox.render import Renderer

ROOT = Path(__file__).resolve().parent.parent


def play(model, level, seed, renderer=None):
    """玩一局。有 renderer 就回傳每一格畫面。"""
    env = HammerClimbEnv(level=level)
    obs, info = env.reset(seed=seed)
    frames, done = [], False
    while not done:
        if renderer is not None:
            frames.append(snapshot(renderer, env, info, None))
        act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        done = term or trunc
    if renderer is not None:
        banner = f"過關 {env.world.time:.1f} 秒" if info["reached_goal"] else "時間到"
        frames.append(snapshot(renderer, env, info, banner))
    return info, frames


def snapshot(renderer, env, info, banner):
    w = env.world
    hud = [f"高度 {w.height:4.1f} m", f"{w.time:4.1f} 秒"]
    surf = renderer.draw(w, hud, banner=banner, best_height=env.best)
    return np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2)).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--level", type=int, default=5)
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--max-tries", type=int, default=60)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pygame.init()
    model = PPO.load(args.model, device="cpu")

    # 1) 先不畫圖快速試很多局，挑出過關的種子
    winners = []
    for seed in range(args.max_tries):
        info, _ = play(model, args.level, seed)
        if info["reached_goal"]:
            winners.append((seed, info["time"]))
            print(f"種子 {seed:3d}：過關，{info['time']:.1f} 秒")
            if len(winners) >= args.n:
                break
    print(f"試了 {seed + 1} 局，挑出 {len(winners)} 局過關")

    # 2) 重玩這幾局並錄下畫面（環境和模型都是確定性的，所以會一模一樣重現）
    rows = int(np.ceil(len(winners) / args.cols))
    W, H, gap = 1280, 720, 4
    tw = (W - gap * (args.cols + 1)) // args.cols
    th = (H - gap * (rows + 1)) // rows
    clips = []
    for k, (seed, _) in enumerate(winners):
        r = Renderer(size=(tw, th), ppm=th / 9.5, font_size=max(12, th // 14))
        _, frames = play(model, args.level, seed, renderer=r)
        clips.append(frames)

    # 3) 拼成格子；短的那局停在最後一格
    n_frames = max(len(c) for c in clips) + 30          # 結尾多停 1 秒
    font = pygame.font.Font(pygame.font.match_font("microsoftjhenghei") or None, max(12, th // 14))
    labels = []
    for k in range(len(clips)):
        img = font.render(f"第 {k + 1} 局", True, (255, 255, 255), (25, 25, 25))
        labels.append(np.transpose(pygame.surfarray.array3d(img), (1, 0, 2)))
    out_frames = []
    ox = (W - (tw * args.cols + gap * (args.cols + 1))) // 2
    oy = (H - (th * rows + gap * (rows + 1))) // 2
    for t in range(n_frames):
        canvas = np.full((H, W, 3), 25, dtype=np.uint8)
        for k, clip in enumerate(clips):
            f = clip[min(t, len(clip) - 1)]
            r, c = divmod(k, args.cols)
            x = ox + gap + c * (tw + gap)
            y = oy + gap + r * (th + gap)
            canvas[y:y + th, x:x + tw] = f
            lab = labels[k]
            lh, lw = lab.shape[:2]
            canvas[y + th - lh - 4:y + th - 4, x + tw - lw - 6:x + tw - 6] = lab
        out_frames.append(canvas)

    name = args.out or f"L{args.level}_grid{len(clips)}.mp4"
    out = ROOT / "recordings" / "sandbox" / Path(args.model).parent.name / name
    path = save_mp4(out_frames, out, fps=30)
    print("輸出：", path, f"（{n_frames / 30:.1f} 秒）")


if __name__ == "__main__":
    main()
