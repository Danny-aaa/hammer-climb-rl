"""驗收＋錄影：讓存下來的模型在真遊戲裡玩（從山腳、正常速度、不讀檔），每局錄成一支 MP4。

用法（在專案資料夾）：
    python -m rl.eval_game checkpoints/game/game2/ckpt_10500000_steps.zip --seconds 90
    python -m rl.eval_game <模型> --episodes 3 --stochastic --no-nn --out-dir recordings/game/grid --port 5701

- 另外開一個遊戲（預設埠 5700），用正常速度、960x540 視窗；模組每次決定截一張圖。
- 白點：16 條探測線打到地形的位置，越受 AI 注意越大越亮（--no-dots 關掉）。
- 神經網路圖：接在畫面下方（--no-nn 關掉）。
- 會印出「路線進度」和「實際高度」隨時間的變化。
- 錄影存在 recordings/game/...（不推上 GitHub）；每局的成績另存成同名 .json。
"""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from stable_baselines3 import PPO

from rl.game_env import RealGameEnv, restore_unity_prefs, snapshot_unity_prefs
from rl.nn_viz import NNPanel, forward
from rl.video import find_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
RAY_START = 16          # 觀察值裡探測線從第 16 格開始（見 RealGameEnv._obs）


def ray_attention(model, obs, n_rays):
    """AI 對每一條探測線有多「在意」：把觀察值稍微改一點，動作會變多少（梯度的大小）。
    這叫 saliency（顯著性）。回傳 0~1，越大代表這個方向對 AI 現在的決定越重要。"""
    t = torch.tensor(obs[None], dtype=torch.float32, requires_grad=True)
    mean = model.policy.get_distribution(t).distribution.mean[0]
    g = torch.zeros(n_rays)
    for k in range(mean.shape[0]):
        grad, = torch.autograd.grad(mean[k], t, retain_graph=True)
        g += grad[0, RAY_START:RAY_START + n_rays].abs()
    g = g.numpy()
    return g / (g.max() + 1e-8)


def play_and_capture(env, model, frames_dir, stochastic, dots, with_nn):
    """玩一局並截圖；回傳 (成績, 每一步的神經網路數值, 決定次數)。"""
    obs, info = env.reset()
    assert env._cmd(f"CONFIG capture {str(frames_dir).replace(' ', '|')}") == "OK"   # 空白用 | 代替
    assert env._cmd(f"CONFIG dots {1 if dots else 0}") == "OK"
    done, n = False, 0
    att = np.zeros(env.N_RAYS)
    nn_log = []           # 第 n 步 = 第 n 張截圖
    timeline = []
    while not done:
        if dots:
            att = 0.6 * att + 0.4 * ray_attention(model, obs, env.N_RAYS)   # 平滑，白點才不會亂閃
            env._cmd("ATTN " + " ".join(f"{a:.3f}" for a in att))
        act, _ = model.predict(obs, deterministic=not stochastic)
        if with_nn:
            layers, value = forward(model, obs)
            nn_log.append((layers, value, np.clip(act, -1, 1)))
        obs, r, term, trunc, info = env.step(act)
        n += 1
        done = term or trunc
        if n % 150 == 0:          # 每 5 秒印一次
            timeline.append((round(info["time"], 1), round(info["progress"], 2), round(info["height"], 2)))
            print(f"  {info['time']:6.1f}s  路線進度 {info['progress']:7.2f} m  最遠 {info['best']:7.2f} m  "
                  f"高度 {info['height']:6.2f} m  摔 {info['falls']}", flush=True)
    env._cmd("CONFIG capture off")
    summary = dict(best=round(info["best"], 2), falls=info["falls"], seconds=round(info["time"], 1),
                   timeline=timeline)
    return summary, nn_log, n


def frames_to_mp4(model, frames_dir, nn_log, seconds, out):
    ff = find_ffmpeg()
    pngs = sorted(frames_dir.glob("[0-9]*.png"))
    if not ff or not pngs:
        return None
    panel = None
    if nn_log:
        panel = NNPanel(model, size=(Image.open(pngs[0]).width, 330))
        panel.choose_neurons([l for l, v, a in nn_log])
    # 同一格畫面裡有兩次決定時，Unity 只會存一張，編號會缺號；重新連續編號，ffmpeg 才讀得完
    for i, p in enumerate(pngs):
        if panel is not None:
            k = min(int(p.stem), len(nn_log) - 1)          # 檔名就是第幾步
            layers, value, a = nn_log[k]
            game = np.asarray(Image.open(p).convert("RGB"))
            Image.fromarray(np.vstack([game, panel.render(layers, value, a)])).save(frames_dir / f"f{i:06d}.png")
            p.unlink()
        else:
            p.rename(frames_dir / f"f{i:06d}.png")
    # 電腦忙的時候畫面張數會變少；用「實際張數 ÷ 遊戲秒數」當每秒張數，播放才會是正常速度
    fps = max(1.0, len(pngs) / max(seconds, 1.0))
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", f"{fps:.3f}", "-i", str(frames_dir / "f%06d.png"),
                    "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)], check=True)
    shutil.rmtree(frames_dir)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--port", type=int, default=5700)
    ap.add_argument("--stochastic", action="store_true", help="用訓練時那種帶隨機的動作（預設用確定性的）")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--name", default=None, help="檔名開頭；預設是模型檔名")
    ap.add_argument("--no-dots", action="store_true", help="不要畫探測線的白點")
    ap.add_argument("--no-nn", action="store_true", help="影片下方不要附神經網路圖")
    args = ap.parse_args()

    model_path = Path(args.model)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "recordings" / "game" / model_path.parent.name
    out_dir = out_dir.resolve()       # 一定要絕對路徑：模組在遊戲裡會把相對路徑當成相對於遊戲資料夾，截圖會不見
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or model_path.stem
    model = PPO.load(model_path, device="cpu")
    prefs = snapshot_unity_prefs()
    env = RealGameEnv(port=args.port, steps_per_frame=0, time_scale=1.0, window=(960, 540),
                      episode_seconds=args.seconds)
    results = []
    try:
        for ep in range(args.episodes):
            stamp = f"{name}_ep{ep + 1}_{int(time.time())}"
            frames_dir = out_dir / stamp
            if frames_dir.exists():
                shutil.rmtree(frames_dir)
            print(f"[{ep + 1}/{args.episodes}] {model_path}，{args.seconds:.0f} 秒，正常速度，"
                  f"{'帶隨機' if args.stochastic else '確定性'}", flush=True)
            summary, nn_log, n = play_and_capture(env, model, frames_dir, args.stochastic,
                                                  not args.no_dots, not args.no_nn)
            out = frames_to_mp4(model, frames_dir, nn_log, summary["seconds"], out_dir / f"{stamp}.mp4")
            summary.update(model=str(model_path), stochastic=args.stochastic, video=str(out) if out else None)
            (out_dir / f"{stamp}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
            results.append(summary)
            print(f"  → 最遠 {summary['best']:.2f} m，摔 {summary['falls']} 次，錄影 {out}", flush=True)
    finally:
        env.close()
        time.sleep(3)
        restore_unity_prefs(prefs)
    return results


if __name__ == "__main__":
    main()
