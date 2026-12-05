"""B 階段：在真遊戲用 PPO 訓練（同時開好幾個遊戲）。

用法（在專案資料夾）：
    python -m rl.train_game --run game1 --n-games 4 --hours 2

- 每個遊戲一個連線埠（5600、5601…），由訓練程式自己開、自己關。
- 只從山腳開始；一局遊戲時間 3 分鐘；進度用遊戲自己的路線進度（公尺）。
- 訓練曲線：runs/game/<run>/（TensorBoard）；模型：checkpoints/game/<run>/。
- 結束時（包含按 Ctrl+C）會關掉所有遊戲，並還原 Unity 自己改掉的設定（解析度等）。
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from rl.game_env import GameRewardConfig, RealGameEnv, restore_unity_prefs, snapshot_unity_prefs

ROOT = Path(__file__).resolve().parent.parent


def make_env(i, args):
    def _f():
        env = RealGameEnv(port=args.base_port + i, steps_per_frame=args.steps_per_frame,
                          episode_seconds=args.episode_seconds, launch_delay=i * 4.0,
                          reward=GameRewardConfig(fall_penalty=args.fall_penalty))
        return Monitor(env)
    return _f


class GameStats(BaseCallback):
    """每局結束時記錄：這局最遠進度、摔幾次；有史以來最遠進度。另外寫一份 JSON 讓人隨時看。"""

    def __init__(self, run_dir, ckpt_dir):
        super().__init__()
        self.run_dir, self.ckpt_dir = run_dir, ckpt_dir
        self.buf = []
        self.record = 0.0
        self.history = []
        self.t0 = time.time()
        self.steps0 = None        # 接著練時，步數不是從 0 開始；速度要扣掉這次開始前的步數

    def _on_step(self):
        if self.steps0 is None:
            self.steps0 = self.num_timesteps
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.buf.append(info)
                if info["best"] > self.record + 0.5:
                    self.record = info["best"]
                    self.model.save(self.ckpt_dir / "record")
                    print(f"[新紀錄] {self.num_timesteps:,} 步：路線進度 {self.record:.1f} m", flush=True)
        return True

    def _on_rollout_end(self):
        if not self.buf:
            return
        best = [i["best"] for i in self.buf]
        falls = [i["falls"] for i in self.buf]
        self.logger.record("game/best_progress_mean", float(np.mean(best)))
        self.logger.record("game/best_progress_max", float(np.max(best)))
        self.logger.record("game/record", self.record)
        self.logger.record("game/falls", float(np.mean(falls)))
        mins = (time.time() - self.t0) / 60
        row = dict(steps=self.num_timesteps, minutes=round(mins, 1), episodes=len(self.buf),
                   best_mean=round(float(np.mean(best)), 2), best_max=round(float(np.max(best)), 2),
                   record=round(self.record, 2), falls=round(float(np.mean(falls)), 2),
                   fps=round((self.num_timesteps - (self.steps0 or 0)) / max(time.time() - self.t0, 1)))
        self.history.append(row)
        print(f"[進度] {mins:6.1f} 分 {self.num_timesteps:>10,} 步 | {len(self.buf)} 局，平均最遠 {row['best_mean']:.1f} m，"
              f"這批最遠 {row['best_max']:.1f} m，紀錄 {self.record:.1f} m，平均摔 {row['falls']:.1f} 次，"
              f"每秒 {row['fps']} 次決定", flush=True)
        (self.run_dir / "history.json").write_text(json.dumps(self.history, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
        self.buf = []


class TimeLimit(BaseCallback):
    def __init__(self, hours):
        super().__init__()
        self.deadline = time.time() + hours * 3600

    def _on_step(self):
        return time.time() < self.deadline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--n-games", type=int, default=4)
    p.add_argument("--hours", type=float, default=2.0, help="最多訓練幾小時")
    p.add_argument("--steps", type=int, default=1_000_000_000)
    p.add_argument("--steps-per-frame", type=int, default=128)
    p.add_argument("--episode-seconds", type=float, default=180.0)
    p.add_argument("--fall-penalty", type=float, default=0.3)
    p.add_argument("--base-port", type=int, default=5600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None, help="從這個模型檔接著練")
    p.add_argument("--ent-coef", type=float, default=0.001,
                   help="鼓勵探索的係數；太小 AI 會很快「只做會的」、不再嘗試新動作")
    p.add_argument("--lr", type=float, default=3e-4, help="學習率；後期太大會「一次改太多」把學會的東西改壞")
    p.add_argument("--target-kl", type=float, default=None,
                   help="每次更新最多讓策略改變多少（KL）；超過就提早停止這輪更新，避免崩掉")
    p.add_argument("--reset-std", type=float, default=None,
                   help="接著練時，把動作的隨機程度（標準差）重設成這個值，讓 AI 重新開始嘗試")
    args = p.parse_args()

    run_dir = ROOT / "runs" / "game" / args.run
    ckpt_dir = ROOT / "checkpoints" / "game" / args.run
    for d in (run_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    prefs = snapshot_unity_prefs()
    env = None
    try:
        env = SubprocVecEnv([make_env(i, args) for i in range(args.n_games)])
        env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.995)
        if args.resume:
            model = PPO.load(args.resume, env=env, device="cpu", tensorboard_log=str(run_dir),
                             custom_objects=dict(ent_coef=args.ent_coef, learning_rate=args.lr,
                                                 lr_schedule=lambda _: args.lr, target_kl=args.target_kl))
            if args.reset_std is not None:
                with torch.no_grad():
                    model.policy.log_std.fill_(math.log(args.reset_std))
            print(f"接著練：{args.resume}（ent_coef={model.ent_coef}，lr={args.lr}，target_kl={model.target_kl}，"
                  f"動作標準差={float(model.policy.log_std.exp().mean()):.2f}）", flush=True)
        else:
            model = PPO(
                "MlpPolicy", env, device="cpu", seed=args.seed, verbose=0,
                n_steps=2048, batch_size=512, n_epochs=10, gamma=0.995, gae_lambda=0.95,
                learning_rate=args.lr, clip_range=0.2, ent_coef=args.ent_coef, target_kl=args.target_kl,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
                tensorboard_log=str(run_dir),
            )
        callbacks = CallbackList([
            GameStats(run_dir, ckpt_dir),
            TimeLimit(args.hours),
            CheckpointCallback(save_freq=max(500_000 // args.n_games, 1), save_path=str(ckpt_dir), name_prefix="ckpt"),
        ])
        print(f"開始訓練 {args.run}：{args.n_games} 個遊戲，最多 {args.hours} 小時", flush=True)
        t0 = time.time()
        model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name="tb", reset_num_timesteps=not args.resume)
        model.save(ckpt_dir / "final")
        env.save(str(ckpt_dir / "vecnormalize.pkl"))
        print(f"結束，花了 {(time.time() - t0) / 60:.1f} 分鐘", flush=True)
    finally:
        if env is not None:
            env.close()
        time.sleep(3)
        restore_unity_prefs(prefs)
        print("已關掉遊戲並還原 Unity 設定", flush=True)


if __name__ == "__main__":
    main()
