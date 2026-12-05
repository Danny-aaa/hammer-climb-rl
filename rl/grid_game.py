"""把好幾支真遊戲的驗收影片拼成九宮格（同步播放），每格標上訓練階段和成績。

用法：
    python -m rl.grid_game clips.json --out recordings/game/grid/grid9.mp4

clips.json：[{"video": "...mp4", "label": "練 50 萬步", "result": "最遠 22 m"}, ...]，依序由左到右、由上到下。
先播完的格子停在最後一格。為了不把 9 支影片全部讀進記憶體，同時開 9 個 ffmpeg 一格一格讀。
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rl.video import find_ffmpeg

FONT = r"C:\Windows\Fonts\msjh.ttc"


class ClipReader:
    def __init__(self, ff, path, w, h, fps=30):
        self.w, self.h = w, h
        self.proc = subprocess.Popen([ff, "-loglevel", "error", "-i", str(path), "-vf", f"scale={w}:{h},fps={fps}",
                                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        self.last = np.zeros((h, w, 3), np.uint8)
        self.done = False

    def read(self):
        if not self.done:
            buf = self.proc.stdout.read(self.w * self.h * 3)
            if len(buf) < self.w * self.h * 3:
                self.done = True
            else:
                self.last = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
        return self.last


def label_img(text, font, pad=6):
    tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    w = int(tmp.textlength(text, font=font)) + pad * 2
    img = Image.new("RGB", (w, font.size + pad * 2), (25, 25, 25))
    ImageDraw.Draw(img).text((pad, pad - 2), text, font=font, fill=(255, 255, 255))
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--size", default="1280x720")
    args = ap.parse_args()

    clips = json.loads(Path(args.clips).read_text(encoding="utf-8"))
    ff = find_ffmpeg()
    W, H = (int(x) for x in args.size.split("x"))
    rows = (len(clips) + args.cols - 1) // args.cols
    gap = 4
    tw = (W - gap * (args.cols + 1)) // args.cols // 2 * 2
    th = (H - gap * (rows + 1)) // rows // 2 * 2
    font = ImageFont.truetype(FONT, max(12, th // 13))
    readers = [ClipReader(ff, c["video"], tw, th) for c in clips]
    tops = [label_img(c["label"], font) for c in clips]
    bottoms = [label_img(c.get("result", ""), font) if c.get("result") else None for c in clips]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 邊拼邊寫進 ffmpeg，不把整支影片放在記憶體裡
    writer = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               "-crf", "23", str(out)], stdin=subprocess.PIPE)
    n = 0
    while True:
        canvas = np.full((H, W, 3), 25, np.uint8)
        for k, r in enumerate(readers):
            f = r.read()
            rr, cc = divmod(k, args.cols)
            x = gap + cc * (tw + gap)
            y = gap + rr * (th + gap)
            canvas[y:y + th, x:x + tw] = f
            lab = tops[k]
            canvas[y:y + lab.shape[0], x:x + lab.shape[1]] = lab
            if bottoms[k] is not None and r.done:          # 這局播完才顯示成績
                b = bottoms[k]
                canvas[y + th - b.shape[0]:y + th, x + tw - b.shape[1]:x + tw] = b
        if all(r.done for r in readers):
            for _ in range(60):          # 結尾停 2 秒
                writer.stdin.write(canvas.tobytes())
            n += 60
            break
        writer.stdin.write(canvas.tobytes())
        n += 1
    writer.stdin.close()
    writer.wait()
    print("輸出：", out, f"（{n / 30:.1f} 秒）")


if __name__ == "__main__":
    main()
