"""步驟 1a 暖身：用 Stable-Baselines3 訓練入門環境。

用法（在專案資料夾執行）：
    python warmup/train.py --env CartPole-v1 --algo ppo --device cpu
    python warmup/train.py --env Pendulum-v1 --algo sac --device cuda

產生的東西：
    runs/warmup/<名稱>/       TensorBoard 紀錄（訓練曲線）
    checkpoints/warmup/<名稱>.zip   訓練好的模型
    runs/warmup/<名稱>/summary.json 花了多久、最後成績
（這三個資料夾都被 .gitignore 排除，不會推上 GitHub。）
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parent.parent

# 超參數（hyperparameters）＝訓練前就要定好、不會被學出來的設定。
# 這裡用 RL Baselines3 Zoo 針對這些環境調好的值，先求「一定會成功」，之後再學怎麼調。
HPARAMS = {
    ("CartPole-v1", "ppo"): dict(
        n_envs=8, total_steps=100_000,
        kwargs=dict(n_steps=32, batch_size=256, gae_lambda=0.8, gamma=0.98,
                    n_epochs=20, ent_coef=0.0, learning_rate=1e-3, clip_range=0.2),
    ),
    ("CartPole-v1", "sac"): None,  # SAC 只能用在連續動作，CartPole 是「左／右」兩選一
    ("Pendulum-v1", "ppo"): dict(
        n_envs=4, total_steps=200_000,
        kwargs=dict(n_steps=1024, gae_lambda=0.95, gamma=0.9, n_epochs=10,
                    ent_coef=0.0, learning_rate=1e-3, clip_range=0.2,
                    use_sde=True, sde_sample_freq=4),
    ),
    ("Pendulum-v1", "sac"): dict(
        n_envs=1, total_steps=50_000,
        kwargs=dict(learning_rate=1e-3),
    ),
}

ALGOS = {"ppo": PPO, "sac": SAC}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--algo", default="ppo", choices=ALGOS)
    p.add_argument("--device", default="cpu", help="cpu 或 cuda")
    p.add_argument("--steps", type=int, default=None, help="總步數；不給就用預設")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    hp = HPARAMS.get((args.env, args.algo))
    if hp is None:
        raise SystemExit(f"{args.algo} 不支援 {args.env}")
    total = args.steps or hp["total_steps"]
    name = f"{args.env.split('-')[0].lower()}_{args.algo}_{args.device}_s{args.seed}"
    log_dir = ROOT / "runs" / "warmup"
    ckpt = ROOT / "checkpoints" / "warmup" / f"{name}.zip"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    # 同時開 n_envs 個環境一起收集經驗（向量化環境）。PPO 很吃這招，SAC 通常只開一個。
    env = make_vec_env(args.env, n_envs=hp["n_envs"], seed=args.seed)

    model = ALGOS[args.algo](
        "MlpPolicy", env, device=args.device, seed=args.seed,
        tensorboard_log=str(log_dir), verbose=0, **hp["kwargs"],
    )

    print(f"開始訓練 {name}：{total:,} 步，網路在 {model.device} 上")
    t0 = time.perf_counter()
    model.learn(total_timesteps=total, tb_log_name=name)
    train_sec = time.perf_counter() - t0
    model.save(ckpt)

    # 驗收：用「不加隨機」的方式玩 20 局，看平均分數
    eval_env = Monitor(gym.make(args.env))
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=20, deterministic=True)

    summary = dict(name=name, env=args.env, algo=args.algo, device=str(model.device),
                   total_steps=total, n_envs=hp["n_envs"], train_seconds=round(train_sec, 1),
                   steps_per_second=round(total / train_sec), eval_mean=round(float(mean_r), 1),
                   eval_std=round(float(std_r), 1))
    # SB3 會在名稱後面加 _1、_2…；找最新的那個資料夾放 summary
    run_dirs = sorted(log_dir.glob(f"{name}_*"), key=lambda d: d.stat().st_mtime)
    (run_dirs[-1] / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
