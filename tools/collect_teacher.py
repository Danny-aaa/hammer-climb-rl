"""模仿學習的資料收集：老師（舊 AI，看 32 個數值）出手，記下學生（新 AI，看 184 個數值）會看到的畫面。

用法：
    python tools/collect_teacher.py --teacher checkpoints/game/game4/best_81.8m.zip --steps 125000 --port 5780 --out runs/distill/teacher_0.npz
    # DAgger（補強）：學生出手、老師在旁邊標答案
    python tools/collect_teacher.py --teacher ... --actor checkpoints/distill/student.zip --steps 60000 --port 5780 --out runs/distill/dagger_0.npz

存的東西（npz）：
    obs        學生看到的觀察值（184 個：前 32 個和老師看到的一樣，後面是小地圖＋鎚頭探測線）
    act_mean   老師在這個畫面「想要」的動作（平均值）
    value      老師預估這局還能拿幾分
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import PPO  # noqa: E402

from rl.game_env import RealGameEnv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def teacher_label(teacher, obs32):
    with torch.no_grad():
        x = torch.as_tensor(obs32[None], dtype=torch.float32)
        mean = teacher.policy.get_distribution(x).distribution.mean[0].numpy()
        value = float(teacher.policy.predict_values(x)[0, 0])
    return mean, value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--actor", default=None, help="誰出手：不給＝老師自己；給學生模型路徑＝DAgger")
    ap.add_argument("--steps", type=int, default=125_000)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mid-start-prob", type=float, default=0.5)
    ap.add_argument("--archive", default=str(ROOT / "runs" / "game" / "game5" / "archive_clean.json"))
    args = ap.parse_args()

    teacher = PPO.load(args.teacher, device="cpu")
    actor = PPO.load(args.actor, device="cpu") if args.actor else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 每個程序用自己一份起點庫，避免同時寫同一個檔
    arch = out.with_name(out.stem + "_archive.json")
    shutil.copy(args.archive, arch)

    env = RealGameEnv(port=args.port, steps_per_frame=128, episode_seconds=180, obs_mode="map",
                      mid_start_prob=args.mid_start_prob, archive_path=arch)
    O, A, V = [], [], []
    t0 = time.time()
    episodes, bests = 0, []
    try:
        obs, info = env.reset()
        while len(O) < args.steps:
            mean, value = teacher_label(teacher, obs[:32])
            O.append(obs.astype(np.float16))
            A.append(mean.astype(np.float32))
            V.append(value)
            if actor is None:
                act, _ = teacher.predict(obs[:32], deterministic=False)     # 老師帶隨機出手，看到的情況比較多
            else:
                act, _ = actor.predict(obs, deterministic=False)
            obs, r, te, tr, info = env.step(act)
            if te or tr:
                episodes += 1
                bests.append((info["start"], round(info["best"], 1)))
                obs, info = env.reset()
            if len(O) % 25_000 == 0:
                print(f"[{args.port}] {len(O):,} 步，{episodes} 局，{(time.time() - t0) / 60:.1f} 分", flush=True)
    finally:
        env.close()
    np.savez_compressed(out, obs=np.stack(O), act_mean=np.stack(A), value=np.array(V, np.float32))
    bottom = [b for s, b in bests if s == "bottom"]
    print(f"[{args.port}] 存好 {out}：{len(O):,} 步，{episodes} 局；從山腳的局最遠 {bottom}", flush=True)


if __name__ == "__main__":
    main()
