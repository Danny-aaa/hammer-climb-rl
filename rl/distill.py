"""模仿學習（behavior cloning / policy distillation）：新 AI（看小地圖）學舊 AI（只看探測線）怎麼出手。

用法：python -m rl.distill runs/distill/teacher_*.npz --teacher checkpoints/game/game4/best_81.8m.zip --out checkpoints/distill/student.zip

做法：
- 學生是一個和訓練用一模一樣的 PPO 模型（觀察值 184 個），之後可以直接接著用 RL 練。
- 動作：讓學生的「動作平均值」盡量等於老師的（均方誤差）。
- 預估分數（value）：也一起學老師的，這樣接 RL 時一開始就有像樣的估計，不會亂更新。
- 動作的隨機程度（std）：直接抄老師的。
"""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO


class _SpaceOnly(gym.Env):
    """只提供觀察／動作空間給 PPO 建模型用，不會真的跑。"""

    def __init__(self, n_obs):
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, np.float32), 0.0, False, True, {}


def load(files):
    O, A, V = [], [], []
    for f in files:
        d = np.load(f)
        O.append(d["obs"].astype(np.float32))
        A.append(d["act_mean"])
        V.append(d["value"])
        print(f"讀入 {f}：{len(d['obs']):,} 筆")
    return np.concatenate(O), np.concatenate(A), np.concatenate(V)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="從這個學生模型接著學（DAgger 用）")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--arch", choices=["mlp256", "mlp512x3", "cnn"], default="mlp256",
                    help="mlp256＝2 層×256（原本）；mlp512x3＝3 層×512；cnn＝小地圖用 CNN 再接 2 層×256")
    args = ap.parse_args()

    O, A, V = load(args.data)
    n = len(O)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    n_val = n // 20
    val, tr = idx[:n_val], idx[n_val:]
    print(f"共 {n:,} 筆，訓練 {len(tr):,}、驗證 {n_val:,}；動作平均值的標準差 {A.std(0).round(3)}")

    teacher = PPO.load(args.teacher, device="cpu")
    if args.init:
        student = PPO.load(args.init, device="cpu")
    else:
        if args.arch == "mlp256":
            pk = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
        elif args.arch == "mlp512x3":
            pk = dict(net_arch=dict(pi=[512, 512, 512], vf=[512, 512, 512]))
        else:
            from rl.policies import MapCNNExtractor
            pk = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), features_extractor_class=MapCNNExtractor,
                      share_features_extractor=True)
        student = PPO("MlpPolicy", _SpaceOnly(O.shape[1]), device="cpu", seed=0, verbose=0,
                      n_steps=2048, batch_size=512, n_epochs=10, gamma=0.995, gae_lambda=0.95,
                      learning_rate=1e-4, clip_range=0.2, ent_coef=0.005, target_kl=0.02, policy_kwargs=pk)
        print(f"網路：{args.arch}，參數 {sum(p.numel() for p in student.policy.parameters()):,} 個")
    pol = student.policy
    with torch.no_grad():
        pol.log_std.copy_(teacher.policy.log_std)          # 隨機程度照抄老師
    params = [p for name, p in pol.named_parameters() if name != "log_std"]
    opt = torch.optim.Adam(params, lr=args.lr)

    Ot, At, Vt = torch.as_tensor(O), torch.as_tensor(A), torch.as_tensor(V)

    def evaluate(ids):
        with torch.no_grad():
            x = Ot[ids]
            mean = pol.get_distribution(x).distribution.mean
            v = pol.predict_values(x)[:, 0]
            mse_a = float(((mean - At[ids]) ** 2).mean())
            r2 = 1 - mse_a / float(At[ids].var(0).mean())
            mse_v = float(((v - Vt[ids]) ** 2).mean())
        return mse_a, r2, mse_v

    for ep in range(args.epochs):
        perm = torch.as_tensor(rng.permutation(tr))
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            x = Ot[b]
            mean = pol.get_distribution(x).distribution.mean
            v = pol.predict_values(x)[:, 0]
            loss = ((mean - At[b]) ** 2).mean() + args.value_weight * ((v - Vt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        mse_a, r2, mse_v = evaluate(torch.as_tensor(val))
        print(f"第 {ep + 1:2d} 輪：驗證 動作誤差 {mse_a:.4f}（像老師的程度 R²={r2:.3f}），預估分數誤差 {mse_v:.4f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    student.save(args.out)
    print("學生模型：", args.out)


if __name__ == "__main__":
    main()
