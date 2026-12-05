"""驗收＋錄影：讓存下來的模型在真遊戲裡玩一局（從山腳、正常速度、不讀檔），錄成 MP4。

用法（在專案資料夾）：
    python -m rl.eval_game checkpoints/game/game1/record.zip --seconds 180

- 另外開一個遊戲（埠 5700），用正常速度、960x540 視窗；模組每次決定截一張圖。
- 會印出「路線進度」和「實際高度」隨時間的變化，用來確認進度數字有沒有亂跳。
- 錄影存在 recordings/game/<run>/（不推上 GitHub）。
"""

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from stable_baselines3 import PPO

from rl.game_env import RealGameEnv, restore_unity_prefs, snapshot_unity_prefs
from rl.video import find_ffmpeg

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--port", type=int, default=5700)
    ap.add_argument("--stochastic", action="store_true", help="用訓練時那種帶隨機的動作（預設用確定性的）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model_path = Path(args.model)
    run = model_path.parent.name
    out = Path(args.out) if args.out else ROOT / "recordings" / "game" / run / f"eval_{model_path.stem}_{int(time.time())}.mp4"
    frames_dir = out.with_suffix("")
    if frames_dir.exists():
        shutil.rmtree(frames_dir)

    model = PPO.load(model_path, device="cpu")
    prefs = snapshot_unity_prefs()
    env = RealGameEnv(port=args.port, steps_per_frame=0, time_scale=1.0, window=(960, 540),
                      episode_seconds=args.seconds)
    try:
        obs, info = env.reset()
        # 路徑裡的空白用 | 代替（模組那邊會換回來）
        assert env._cmd(f"CONFIG capture {str(frames_dir).replace(' ', '|')}") == "OK"
        print(f"開始驗收：{model_path}，{args.seconds:.0f} 秒，正常速度")
        done, n, best = False, 0, info["progress"]
        while not done:
            act, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, r, term, trunc, info = env.step(act)
            n += 1
            done = term or trunc
            if n % 150 == 0:          # 每 5 秒印一次
                print(f"  {info['time']:6.1f}s  路線進度 {info['progress']:7.2f} m  最遠 {info['best']:7.2f} m  "
                      f"高度 {info['height']:6.2f} m  摔 {info['falls']}")
        env._cmd("CONFIG capture off")
        print(f"結束：最遠路線進度 {info['best']:.2f} m，摔 {info['falls']} 次")
    finally:
        env.close()
        time.sleep(3)
        restore_unity_prefs(prefs)

    ff = find_ffmpeg()
    if ff and frames_dir.exists():
        # 同一格畫面裡有兩次決定時，Unity 只會存一張，編號會有缺號；重新連續編號，ffmpeg 才讀得完
        pngs = sorted(frames_dir.glob("*.png"))
        for i, p in enumerate(pngs):
            p.rename(frames_dir / f"f{i:06d}.png")
        # 電腦忙的時候畫面張數會變少；用「實際張數 ÷ 遊戲秒數」當影片的每秒張數，播放才會是正常速度
        fps = max(1.0, len(pngs) / max(info["time"], 1.0))
        print(f"截到 {len(pngs)} 張圖（{n} 次決定），影片每秒 {fps:.1f} 張")
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", f"{fps:.3f}", "-i", str(frames_dir / "f%06d.png"),
                        "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)], check=True)
        shutil.rmtree(frames_dir)
        print("錄影：", out)


if __name__ == "__main__":
    main()
