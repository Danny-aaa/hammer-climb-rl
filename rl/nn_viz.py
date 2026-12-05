"""把 AI 的神經網路畫成一張圖（影片下方那一塊）。

由左到右：輸入（32 個觀察值）→ 隱藏層 1 → 隱藏層 2 → 輸出（滑鼠移動 dx, dy）。
- 隱藏層各有 256 個神經元，全畫會糊成一片，只挑「整局變化最大」的幾個來畫。
- 顏色：正值偏橘、負值偏藍，越亮代表數值越大（絕對值越大）。
- 連線：每個神經元只畫權重最大的幾條；這一步「傳過去的訊號」越強就越亮。
- 右側：這一步實際的滑鼠移動方向（箭頭）＋ AI 自己預估這局還能拿幾分（value）。
"""

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = r"C:\Windows\Fonts\msjh.ttc"
BG = (18, 20, 26)
INK = (235, 235, 235)
INK2 = (150, 155, 165)
POS = np.array([244, 114, 48])     # 正值：橘
NEG = np.array([51, 140, 237])     # 負值：藍
MID = np.array([60, 64, 74])       # 接近 0：深灰

# 觀察值的分組（和 RealGameEnv._obs 的順序一致）
GROUPS = [("進度", 0, 2), ("身體", 2, 7), ("鎚子", 7, 16), ("探測線", 16, 32)]


def color(v):
    """v 在 -1~1：負藍、正橘，接近 0 是深灰。"""
    v = float(np.clip(v, -1, 1))
    c = MID + (POS - MID) * v if v >= 0 else MID + (NEG - MID) * (-v)
    return tuple(int(x) for x in c)


def forward(model, obs):
    """跑一次策略網路，回傳每一層的數值：輸入、隱藏 1、隱藏 2、輸出（動作平均）、value。"""
    net = model.policy.mlp_extractor.policy_net
    with torch.no_grad():
        x = torch.as_tensor(obs[None], dtype=torch.float32)
        h1 = net[1](net[0](x))
        h2 = net[3](net[2](h1))
        out = model.policy.action_net(h2)
        value = model.policy.predict_values(x)
    return [obs.astype(np.float32), h1[0].numpy(), h2[0].numpy(), out[0].numpy()], float(value[0, 0])


class NNPanel:
    def __init__(self, model, size=(960, 330), n_hidden_shown=24, edges_per_node=3):
        self.model = model
        self.w, self.h = size
        self.nh = n_hidden_shown
        self.k = edges_per_node
        net = model.policy.mlp_extractor.policy_net
        self.W = [net[0].weight.detach().numpy(), net[2].weight.detach().numpy(),
                  model.policy.action_net.weight.detach().numpy()]      # 形狀：(輸出, 輸入)
        self.font = ImageFont.truetype(FONT_PATH, 15)
        self.font_s = ImageFont.truetype(FONT_PATH, 12)
        self.shown = None

    def choose_neurons(self, acts_list):
        """從整局的紀錄挑出變化最大的隱藏神經元。"""
        h1 = np.stack([a[1] for a in acts_list])
        h2 = np.stack([a[2] for a in acts_list])
        s1 = np.sort(np.argsort(h1.std(0))[-self.nh:])
        s2 = np.sort(np.argsort(h2.std(0))[-self.nh:])
        self.shown = [np.arange(self.W[0].shape[1]), s1, s2, np.arange(self.W[2].shape[0])]
        self._layout()

    def _layout(self):
        xs = [90, 330, 560, 760]
        top, bottom = 34, self.h - 16
        self.pos = []
        for li, idx in enumerate(self.shown):
            n = len(idx)
            if li == 3:
                ys = [self.h * 0.4, self.h * 0.6]
            else:
                ys = np.linspace(top, bottom, n) if n > 1 else [self.h / 2]
            self.pos.append([(xs[li], float(y)) for y in ys])
        # 每個顯示的神經元，挑權重最大的幾條「來自前一層、也有顯示的神經元」的連線
        self.edges = []
        for li in range(3):
            W = self.W[li][np.ix_(self.shown[li + 1], self.shown[li])]   # (顯示的後層, 顯示的前層)
            e = []
            for j in range(W.shape[0]):
                for i in np.argsort(np.abs(W[j]))[-self.k:]:
                    e.append((i, j, W[j, i]))
            self.edges.append(e)

    def render(self, acts, value, action):
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img, "RGBA")
        vals = [acts[li][self.shown[li]] for li in range(4)]
        # 輸入值範圍不一，壓到 -1~1 方便上色
        vals[0] = np.tanh(vals[0] * 1.5)
        vals[3] = np.tanh(vals[3])

        # 連線（先畫，神經元蓋在上面）
        for li in range(3):
            src = vals[li]
            sig = [abs(src[i] * w) for i, j, w in self.edges[li]]
            m = max(sig) + 1e-6
            for (i, j, w), s in zip(self.edges[li], sig):
                a = int(25 + 200 * (s / m) ** 1.5)
                c = color(np.sign(w * src[i]))
                (x0, y0), (x1, y1) = self.pos[li][i], self.pos[li + 1][j]
                d.line([(x0, y0), (x1, y1)], fill=c + (a,), width=1)

        # 神經元
        radius = [4, 5, 5, 11]
        for li in range(4):
            r = radius[li]
            for (x, y), v in zip(self.pos[li], vals[li]):
                d.ellipse([x - r, y - r, x + r, y + r], fill=color(v), outline=(90, 95, 105))

        # 標題與分組標籤
        for x, t in ((90, "輸入（看到的）"), (330, "隱藏層 1"), (560, "隱藏層 2"), (760, "輸出（滑鼠）")):
            tw = d.textlength(t, font=self.font)
            d.text((x - tw / 2, 6), t, font=self.font, fill=INK)
        for name, a, b in GROUPS:
            ys = [self.pos[0][i][1] for i in range(a, b)]
            ymid = (min(ys) + max(ys)) / 2
            d.line([(70, min(ys)), (70, max(ys))], fill=INK2, width=1)
            tw = d.textlength(name, font=self.font_s)
            d.text((64 - tw, ymid - 8), name, font=self.font_s, fill=INK2)
        for (x, y), t in zip(self.pos[3], ("左右", "上下")):
            d.text((x + 16, y - 9), t, font=self.font_s, fill=INK2)

        # 右側：這一步的滑鼠方向箭頭＋預估分數
        cx, cy, R = 880, self.h * 0.45, 48
        d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(70, 75, 85), width=1)
        ax, ay = np.clip(action, -1, 1)
        ex, ey = cx + ax * R, cy - ay * R
        d.line([(cx, cy), (ex, ey)], fill=INK, width=3)
        d.ellipse([ex - 4, ey - 4, ex + 4, ey + 4], fill=INK)
        t = "滑鼠移動"
        d.text((cx - d.textlength(t, font=self.font_s) / 2, cy - R - 20), t, font=self.font_s, fill=INK2)
        t = f"預估分數 {value:+.1f}"
        d.text((cx - d.textlength(t, font=self.font) / 2, cy + R + 10), t, font=self.font, fill=INK)
        return np.asarray(img)
