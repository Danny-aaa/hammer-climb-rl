"""步驟 1c：在練習場用 PPO 訓練，課程式由易到難。

用法（在專案資料夾）：
    python -m rl.train_sandbox --run pilot_L0 --start-level 0 --end-level 0 --steps 2000000
    python -m rl.train_sandbox --run curriculum1 --start-level 0 --end-level 5 --steps 30000000

流程：
- 8 個練習場同時跑（SubprocVecEnv），PPO 用 CPU。
- 每隔一段時間做一次「驗收」：用目前這關、從起點、不能讀檔，跑 10 局（起點有一點隨機）。
  過關率達標 → 存一份模型、錄一段影片、換下一關。
- 驗收時如果打破這關的最高紀錄，也錄一段影片（最多 30 秒）。
- 訓練曲線記在 runs/sandbox/<run>/（用 TensorBoard 看），模型存在 checkpoints/sandbox/<run>/。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from sandbox.env import HammerClimbEnv, RewardConfig
from sandbox.levels import LEVELS
from rl.video import save_mp4

ROOT = Path(__file__).resolve().parent.parent


class EpisodeStats(BaseCallback):
    """每局結束時收集：最高高度、是否過關、摔幾次；每輪更新時寫進 TensorBoard。"""

    def __init__(self):
        super().__init__()
        self.buf = []

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.buf.append(info)
        return True

    def _on_rollout_end(self):
        if not self.buf:
            return
        self.logger.record("climb/best_height", float(np.mean([i["best"] for i in self.buf])))
        self.logger.record("climb/goal_rate", float(np.mean([i["reached_goal"] for i in self.buf])))
        self.logger.record("climb/falls", float(np.mean([i["falls"] for i in self.buf])))
        self.logger.record("climb/episodes", len(self.buf))
        self.buf = []


class CurriculumEval(BaseCallback):
    """定期驗收；過關就換下一關，破紀錄就錄影。"""

    def __init__(self, args, run_dir, ckpt_dir, rec_dir):
        super().__init__()
        self.a = args
        self.level = args.start_level
        self.run_dir, self.ckpt_dir, self.rec_dir = run_dir, ckpt_dir, rec_dir
        self.next_eval = args.eval_freq
        self.records = {}          # 每關驗收的最高紀錄
        self.history = []
        self.t0 = time.time()

    def _make_env(self, render=False):
        return HammerClimbEnv(level=self.level, render_mode="rgb_array" if render else None,
                              reward=RewardConfig(fall_penalty=self.a.fall_penalty))

    def _run_episode(self, seed, render=False):
        env = self._make_env(render)
        obs, info = env.reset(seed=seed)
        frames, done = [], False
        while not done:
            if render:
                frames.append(env.render())
            act, _ = self.model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        if render:
            frames.append(env.render())
        env.close()
        return info, frames

    def _record(self, seed, tag):
        _, frames = self._run_episode(seed, render=True)
        frames = frames[-30 * 30:]           # 最多留最後 30 秒（每秒 30 格）
        path = self.rec_dir / f"{tag}.mp4"
        out = save_mp4(frames, path, fps=30)
        if out:
            print(f"    錄影：{out}")

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.a.eval_freq

        seeds = list(range(1000, 1000 + self.a.eval_episodes))
        results = [self._run_episode(s)[0] for s in seeds]
        success = float(np.mean([r["reached_goal"] for r in results]))
        bests = [r["best"] for r in results]
        lv = LEVELS[self.level]
        mins = (time.time() - self.t0) / 60
        print(f"[驗收] {self.num_timesteps:>10,} 步 {mins:6.1f} 分 | {lv.name}：過關率 {success:.0%}，"
              f"平均最高 {np.mean(bests):.2f} m，最好 {max(bests):.2f} m")
        self.logger.record("eval/success_rate", success)
        self.logger.record("eval/best_height_mean", float(np.mean(bests)))
        self.logger.record("eval/best_height_max", float(max(bests)))
        self.logger.record("curriculum/level", self.level)
        self.history.append(dict(steps=self.num_timesteps, minutes=round(mins, 1), level=self.level,
                                 success=success, best_mean=float(np.mean(bests)), best_max=float(max(bests))))
        (self.run_dir / "eval_history.json").write_text(json.dumps(self.history, ensure_ascii=False, indent=1),
                                                        encoding="utf-8")

        # 破紀錄就錄影（至少高 0.5 公尺才算，避免一直錄）
        top = max(bests)
        if top > self.records.get(self.level, 0.0) + 0.5:
            self.records[self.level] = top
            self._record(seeds[int(np.argmax(bests))], f"L{self.level}_record_{top:.1f}m_{self.num_timesteps}")

        if success >= self.a.pass_rate:
            print(f"    ★ {lv.name} 通過驗收！")
            self.model.save(self.ckpt_dir / f"passed_L{self.level}")
            ok = [s for s, r in zip(seeds, results) if r["reached_goal"]]
            if ok:
                self._record(ok[0], f"L{self.level}_passed_{self.num_timesteps}")
            self.history[-1]["passed"] = True
            if self.level >= self.a.end_level:
                print("    全部目標關卡都通過了，停止訓練。")
                return False
            self.level += 1
            self.training_env.env_method("set_curriculum", self.level, self.a.review_prob)
            print(f"    → 換到 {LEVELS[self.level].name}")
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="這次訓練的名字")
    p.add_argument("--start-level", type=int, default=0)
    p.add_argument("--end-level", type=int, default=5)
    p.add_argument("--steps", type=int, default=5_000_000, help="最多訓練幾次決定（所有環境加總）")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--eval-freq", type=int, default=200_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--pass-rate", type=float, default=0.8)
    p.add_argument("--review-prob", type=float, default=0.2, help="複習舊關卡的機率")
    p.add_argument("--fall-penalty", type=float, default=2.0, help="每摔 1 公尺扣幾分；0 = 關掉")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None, help="從這個模型檔接著練")
    args = p.parse_args()

    run_dir = ROOT / "runs" / "sandbox" / args.run
    ckpt_dir = ROOT / "checkpoints" / "sandbox" / args.run
    rec_dir = ROOT / "recordings" / "sandbox" / args.run
    for d in (run_dir, ckpt_dir, rec_dir):
        d.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    env = make_vec_env(HammerClimbEnv, n_envs=args.n_envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(level=args.start_level, reward=RewardConfig(fall_penalty=args.fall_penalty)))
    # 獎勵正規化：把獎勵縮放到穩定的範圍，PPO 比較好學（觀察已經自己正規化過了）
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.995)

    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy", env, device="cpu", seed=args.seed, verbose=0,
            n_steps=1024, batch_size=512, n_epochs=10,
            gamma=0.995,          # 一局很長（每秒 30 次決定），要看得比較遠
            gae_lambda=0.95, learning_rate=3e-4, clip_range=0.2, ent_coef=0.001,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            tensorboard_log=str(run_dir),
        )

    callbacks = CallbackList([
        EpisodeStats(),
        CurriculumEval(args, run_dir, ckpt_dir, rec_dir),
        CheckpointCallback(save_freq=max(1_000_000 // args.n_envs, 1), save_path=str(ckpt_dir), name_prefix="ckpt"),
    ])
    print(f"開始訓練 {args.run}：L{args.start_level} → L{args.end_level}，最多 {args.steps:,} 次決定")
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name="tb")
    model.save(ckpt_dir / "final")
    env.save(str(ckpt_dir / "vecnormalize.pkl"))
    print(f"結束，花了 {(time.time() - t0) / 60:.1f} 分鐘")


if __name__ == "__main__":
    main()
