"""把一連串畫面存成 MP4（用 ffmpeg）。

ffmpeg 位置：環境變數 FFMPEG，沒設就找 E:\\Cladue_Agent\\packages\\bin\\ffmpeg.exe，再找 PATH。
錄影存在 recordings/（不推上 GitHub）。
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

DEFAULT_FFMPEG = r"E:\Cladue_Agent\packages\bin\ffmpeg.exe"


def find_ffmpeg():
    for cand in (os.environ.get("FFMPEG"), DEFAULT_FFMPEG, shutil.which("ffmpeg")):
        if cand and Path(cand).exists():
            return cand
    return None


def save_mp4(frames, path, fps=30):
    """frames：list of (H, W, 3) uint8。回傳存好的路徑；找不到 ffmpeg 就回傳 None。"""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None or not frames:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    return path if proc.returncode == 0 else None
