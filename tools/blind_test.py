"""蒙眼測試＋注意力統計：AI 到底有沒有在「看」地形？

用法：python tools/blind_test.py <模型.zip> --episodes 20 --port 5760

1. 正常玩 N 局（快轉，跟訓練一樣、帶隨機），每 10 步記一次觀察值。
2. 蒙眼玩 N 局：16 條探測線全部換成 1.0（＝什麼都沒看到）再給 AI。
3. 用記下來的觀察值算「動作對每一組輸入有多敏感」：
   |∂動作/∂輸入| × 該輸入在整局中的標準差（考慮到每個輸入平常變化多大），再按組加總。
4. 數鎚子轉動方向：鉸鏈轉速為負（順時針）的比例。
結果存成 runs/eval/blind_<模型名>.json。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import PPO  # noqa: E402

from rl.game_env import RealGameEnv  # noqa: E402

GROUPS = {"進度＋時間": [0, 1, 15], "身體": [2, 3, 4, 5, 6], "鎚子": [7, 8, 9, 10, 11, 12, 13, 14],
          "探測線": list(range(16, 32))}


def play(env, model, n, blind, log_obs):
    bests, cw, total, obs_log = [], 0, 0, []
    for ep in range(n):
        obs, info = env.reset()
        done, k = False, 0
        while not done:
            o = obs.copy()
            if blind:
                o[16:32] = 1.0                      # 身體探測線：什麼都沒看到
                if o.shape[0] > 32:                 # map 模式：小地圖全空、鎚頭探測線什麼都沒看到
                    n_map = env.map_n ** 2
                    o[32:32 + n_map] = 0.0
                    o[32 + n_map:] = 1.0
            if log_obs and k % 10 == 0:
                obs_log.append(o.copy())
            act, _ = model.predict(o, deterministic=False)
            obs, r, te, tr, info = env.step(act)
            done = te or tr
            k += 1
            hs = env.last_raw["hinge_speed"]
            if abs(hs) > 20:                 # 只算鎚子真的在轉的時候（每秒 20 度以上）
                total += 1
                cw += hs < 0
        bests.append(info["best"])
        print(f"{'蒙眼' if blind else '正常'} 第 {ep + 1} 局：最遠 {info['best']:.1f} m", flush=True)
    return bests, (cw / total if total else None), obs_log


def sensitivity(model, obs_log):
    X = torch.tensor(np.stack(obs_log), dtype=torch.float32, requires_grad=True)
    mean = model.policy.get_distribution(X).distribution.mean        # (N, 2)
    g = torch.zeros_like(X)
    for k in range(mean.shape[1]):
        gk, = torch.autograd.grad(mean[:, k].sum(), X, retain_graph=True)
        g += gk.abs()
    imp = (g.mean(0) * X.detach().std(0)).numpy()                     # 敏感度 × 平常變化量
    groups = dict(GROUPS)
    if X.shape[1] > 32:
        n_extra = X.shape[1] - 32
        groups["小地圖"] = list(range(32, 32 + n_extra - 8))
        groups["鎚頭探測線"] = list(range(X.shape[1] - 8, X.shape[1]))
    per_group = {name: float(imp[idx].sum()) for name, idx in groups.items()}
    tot = sum(per_group.values())
    return {k: round(v / tot, 3) for k, v in per_group.items()}, imp.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--port", type=int, default=5760)
    ap.add_argument("--obs-mode", choices=["rays", "map"], default="rays")
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    env = RealGameEnv(port=args.port, steps_per_frame=128, episode_seconds=180, obs_mode=args.obs_mode)
    t0 = time.time()
    try:
        normal, cw_n, obs_log = play(env, model, args.episodes, blind=False, log_obs=True)
        blind, cw_b, _ = play(env, model, args.episodes, blind=True, log_obs=False)
    finally:
        env.close()
    share, imp = sensitivity(model, obs_log)

    def stats(b):
        b = np.array(b)
        return dict(mean=round(float(b.mean()), 1), median=round(float(np.median(b)), 1),
                    p49=round(float((b >= 48.5).mean()), 2), p88=round(float((b >= 88).mean()), 2), all=b.round(1).tolist())

    res = dict(model=args.model, episodes=args.episodes, normal=stats(normal), blind=stats(blind),
               clockwise_share_normal=round(cw_n, 3), clockwise_share_blind=round(cw_b, 3),
               importance_share=share, importance_per_input=imp, minutes=round((time.time() - t0) / 60, 1))
    out = Path(__file__).resolve().parent.parent / "runs" / "eval" / f"blind_{Path(args.model).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "importance_per_input"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
