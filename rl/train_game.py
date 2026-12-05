"""B 階段：在真遊戲用 PPO 訓練（同時開好幾個遊戲）。

用法（在專案資料夾）：
    python -m rl.train_game --run game1 --n-games 4 --hours 2

- 每個遊戲一個連線埠（5600、5601…），由訓練程式自己開、自己關。
- 一局遊戲時間 3 分鐘；進度用遊戲自己的路線進度（公尺）。
- --mid-start-prob：部分局從 AI 自己到過的遠處開始（起點庫存在 runs/game/<run>/archive_*.json）。
- 自動存最好模型：checkpoints/game/<run>/best.zip（用最近 40 局「從山腳開始」的平均最遠判斷）。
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


def make_env(i, args, run_dir):
    def _f():
        env = RealGameEnv(port=args.base_port + i, steps_per_frame=args.steps_per_frame,
                          episode_seconds=args.episode_seconds, launch_delay=i * 4.0,
                          reward=GameRewardConfig(fall_penalty=args.fall_penalty, energy=args.energy),
                          mid_start_prob=args.mid_start_prob,
                          archive_path=run_dir / f"archive_{i}.json", obs_mode=args.obs_mode)
        return Monitor(env)
    return _f


class GameStats(BaseCallback):
    """每局結束時記錄成績，分成「從山腳開始」和「從中途開始」兩種。

    - 自動存最好模型：用「最近 best_window 局從山腳開始」的平均最遠當分數（這跟我們的驗收方式一樣：
      從山腳、帶隨機），超過以前最好的分數就存成 best.zip。不用一局的運氣（那是 record.zip）。
    - 另外寫 history.json 讓人隨時看。
    """

    def __init__(self, run_dir, ckpt_dir, best_window=40):
        super().__init__()
        self.run_dir, self.ckpt_dir = run_dir, ckpt_dir
        self.buf = []
        self.bottom_recent = []
        self.best_window = best_window
        self.best_score = -1.0
        self.record = 0.0
        self.history = []
        self.t0 = time.time()
        self.steps0 = None        # 接著練時，步數不是從 0 開始；速度要扣掉這次開始前的步數

    def _on_step(self):
        if self.steps0 is None:
            self.steps0 = self.num_timesteps
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done:
                continue
            self.buf.append(info)
            if info.get("start") == "bottom":
                self.bottom_recent = (self.bottom_recent + [info["best"]])[-self.best_window:]
                if info["best"] > self.record + 0.5:
                    self.record = info["best"]
                    self.model.save(self.ckpt_dir / "record")
                    print(f"[新紀錄] {self.num_timesteps:,} 步：從山腳爬到路線進度 {self.record:.1f} m", flush=True)
                if len(self.bottom_recent) >= self.best_window:
                    score = float(np.mean(self.bottom_recent))
                    if score > self.best_score + 0.5:
                        self.best_score = score
                        self.model.save(self.ckpt_dir / "best")
                        p88 = float(np.mean(np.array(self.bottom_recent) >= 88))
                        (self.ckpt_dir / "best.json").write_text(json.dumps(dict(
                            steps=self.num_timesteps, score=round(score, 2), p88=round(p88, 3),
                            window=self.best_window), ensure_ascii=False), encoding="utf-8")
                        print(f"[最好模型] {self.num_timesteps:,} 步：最近 {self.best_window} 局山腳平均最遠 "
                              f"{score:.1f} m（到牆腳 {p88:.0%}），存成 best.zip", flush=True)
        return True

    def _on_rollout_end(self):
        if not self.buf:
            return
        bottom = [i for i in self.buf if i.get("start") == "bottom"]
        mid = [i for i in self.buf if i.get("start") == "mid"]
        falls = [i["falls"] for i in self.buf]
        mins = (time.time() - self.t0) / 60
        row = dict(steps=self.num_timesteps, minutes=round(mins, 1), episodes=len(self.buf),
                   bottom_n=len(bottom), mid_n=len(mid),
                   bottom_best_mean=round(float(np.mean([i["best"] for i in bottom])), 2) if bottom else None,
                   mid_gain_mean=round(float(np.mean([i["best"] - i["start_progress"] for i in mid])), 2) if mid else None,
                   best_max=round(float(np.max([i["best"] for i in self.buf])), 2),
                   rolling_bottom=round(float(np.mean(self.bottom_recent)), 2) if self.bottom_recent else None,
                   best_score=round(self.best_score, 2), record=round(self.record, 2),
                   falls=round(float(np.mean(falls)), 2),
                   fps=round((self.num_timesteps - (self.steps0 or 0)) / max(time.time() - self.t0, 1)))
        if bottom:
            self.logger.record("game/bottom_best_mean", row["bottom_best_mean"])
        if mid:
            self.logger.record("game/mid_gain_mean", row["mid_gain_mean"])
        if self.bottom_recent:
            self.logger.record("game/rolling_bottom", row["rolling_bottom"])
        self.logger.record("game/record", self.record)
        self.logger.record("game/falls", row["falls"])
        self.history.append(row)
        print(f"[進度] {mins:6.1f} 分 {self.num_timesteps:>10,} 步 | 山腳 {len(bottom)} 局平均最遠 "
              f"{row['bottom_best_mean']}，中途 {len(mid)} 局平均多爬 {row['mid_gain_mean']} m，"
              f"最近 {len(self.bottom_recent)} 局山腳平均 {row['rolling_bottom']}，最好 {self.best_score:.1f}，"
              f"紀錄 {self.record:.1f} m，每秒 {row['fps']} 次決定", flush=True)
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
    p.add_argument("--obs-mode", choices=["rays", "map"], default="rays",
                   help="rays＝舊的 32 個觀察值；map＝再加 6×6 公尺周圍小地圖與鎚頭探測線（184 個）")
    p.add_argument("--energy", type=float, default=0.0, help="耗體力扣分：每次決定扣 energy × 動作大小²")
    p.add_argument("--mid-start-prob", type=float, default=0.0,
                   help="每局從「起點庫」（AI 自己到過的遠處）開始的機率；0 = 只從山腳")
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
        env = SubprocVecEnv([make_env(i, args, run_dir) for i in range(args.n_games)])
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
