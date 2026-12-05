"""真遊戲（Getting Over It）的 Gymnasium 環境：透過 HammerClimbBridge 模組控制遊戲。

介面跟練習場（sandbox/env.py）一樣：32 個觀察值、2 個動作（假滑鼠移動量）。
需要：遊戲已裝 BepInEx 和 HammerClimbBridge（mod/build.ps1 -Project bridge -Install）。

B 階段決定（PLAN.md）：
- 進度用遊戲自己的「路線進度」（沿著路線曲線走了幾公尺）
- 只從山腳開始；一局遊戲時間 3 分鐘
- 突破這局最高進度才給分；摔落扣分開但小
"""

import json
import math
import random
import socket
import subprocess
import time
import winreg
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

GAME_DIR = Path(r"G:\SteamLibrary\steamapps\common\Getting Over It")
GAME_EXE = GAME_DIR / "GettingOverIt.exe"
REG_KEY = r"Software\Bennett Foddy\Getting Over It"
N_BASE = 15          # 模組回傳的基本欄位數（見 HammerClimbBridge.ObsNames）
BOTTOM_Y = -2.356    # 山腳起點的身體高度（實測），第一局就從中途開始時當高度基準


# ---------------------------------------------------------------- 存檔保護：Unity 自己會改的設定
def snapshot_unity_prefs():
    """記下 Unity 引擎會自己改掉的值（解析度、全螢幕等），訓練結束後還原。遊戲進度不在這裡面。"""
    saved = {}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_KEY) as k:
            i = 0
            while True:
                try:
                    name, val, typ = winreg.EnumValue(k, i)
                except OSError:
                    break
                if name.startswith("Screenmanager") or name.startswith("unity."):
                    saved[name] = (val, typ)
                i += 1
    except OSError:
        pass
    return saved


def restore_unity_prefs(saved):
    if not saved:
        return
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_KEY, 0, winreg.KEY_SET_VALUE) as k:
        for name, (val, typ) in saved.items():
            winreg.SetValueEx(k, name, 0, typ, val)


# ---------------------------------------------------------------- 啟動遊戲
def launch_game(port, win=(480, 270)):
    w, h = win
    return subprocess.Popen([str(GAME_EXE), "-hcport", str(port), "-hcwin", f"{w}x{h}",
                             "-screen-fullscreen", "0", "-screen-width", str(w), "-screen-height", str(h)],
                            cwd=str(GAME_DIR))


@dataclass
class GameRewardConfig:
    progress: float = 1.0          # 每突破最高路線進度 1 公尺給幾分
    time_penalty: float = 0.001    # 每次決定扣一點
    fall_penalty: float = 0.3      # 每摔 1 公尺扣幾分（決定：開但小；設 0 關掉）
    fall_threshold: float = 1.0    # 退後小於這個不算摔
    energy: float = 0.0            # 耗體力：每次決定扣 energy × 動作大小²（讓「一直用力轉圈」變得不划算）


class RealGameEnv(gym.Env):
    metadata = {"render_modes": []}
    N_RAYS = 16

    def __init__(self, port=5555, launch=True, frame_skip=4, steps_per_frame=64, time_scale=1.0,
                 action_scale=2.0, episode_seconds=180.0, reward: GameRewardConfig | None = None,
                 connect_timeout=240.0, window=(480, 270), launch_delay=0.0,
                 mid_start_prob=0.0, archive_min=40.0, archive_bucket=5.0, archive_top=3,
                 archive_path=None, obs_mode="rays", map_size=6.0, map_cell=0.5, tip_rays=8):
        """
        port            模組的連線埠（每個遊戲一個）
        launch          True：由這個環境自己開遊戲；False：連到已經開好的遊戲
        steps_per_frame 每格畫面固定跑幾個物理步（越大越快、畫面越少更新）；0 = 正常即時（驗收用）
        time_scale      只在即時模式（steps_per_frame=0）用
        action_scale    動作 ±1 對應假滑鼠軸值 ±action_scale（步驟 0 測過：1 左右剛好、3 會暴衝）
        episode_seconds 一局的遊戲時間（決定：3 分鐘）
        """
        super().__init__()
        self.port, self.launch, self.window = port, launch, window
        self.frame_skip, self.time_scale, self.steps_per_frame = frame_skip, time_scale, steps_per_frame
        self.action_scale = action_scale
        self.episode_seconds = episode_seconds
        self.rcfg = reward or GameRewardConfig()
        self.connect_timeout = connect_timeout
        # 觀察模式：rays＝舊的（16 個數值＋16 條身體探測線）；
        # map＝再加上 6×6 公尺周圍小地圖（每 0.5 公尺一格）＋鎚頭 8 條短探測線
        self.obs_mode = obs_mode
        self.map_size, self.map_cell, self.tip_rays = map_size, map_cell, tip_rays
        self.map_n = int(round(map_size / map_cell)) if obs_mode == "map" else 0
        n_extra = self.map_n ** 2 + (tip_rays if obs_mode == "map" else 0)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(16 + self.N_RAYS + n_extra,), dtype=np.float32)
        self.launch_delay = launch_delay   # 好幾個遊戲同時開時錯開啟動，避免一起讀檔卡住

        # ---- 從中途開始練（Go-Explore 簡化版）----
        # 每局有 mid_start_prob 的機率不從山腳開始，而是從「起點庫」裡 AI 自己到過的遠處開始。
        # 起點庫：路線進度超過 archive_min 公尺、身體穩定時，每 archive_bucket 公尺存一個狀態。
        # 挑起點時從最遠的 archive_top 格裡隨機挑，讓 AI 多練「卡住的地方」。
        self.mid_start_prob = mid_start_prob
        self.archive_min, self.archive_bucket, self.archive_top = archive_min, archive_bucket, archive_top
        self.archive_path = Path(archive_path) if archive_path else None
        self.archive = {}                  # 格子編號 → [(進度, 狀態 base64), ...]
        self._archive_added = 0
        if self.archive_path and self.archive_path.exists():
            data = json.loads(self.archive_path.read_text(encoding="utf-8"))
            self.archive = {int(k): [tuple(x) for x in v] for k, v in data.items()}
        self.proc = None
        self.sock = None
        self.f = None
        self.start_y = None
        self.start_kind = "bottom"
        self.start_progress = 0.0
        self._cells_saved_this_ep = set()
        self._still_steps = 0

    # ------------------------------------------------------------ 連線
    def _connect(self):
        if self.launch and (self.proc is None or self.proc.poll() is not None):
            if self.proc is None and self.launch_delay > 0:
                time.sleep(self.launch_delay)
            self.proc = launch_game(self.port, self.window)
        t0 = time.time()
        while True:
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
                break
            except OSError:
                if time.time() - t0 > self.connect_timeout:
                    raise TimeoutError(f"連不上遊戲（埠 {self.port}）")
                if self.launch and self.proc.poll() is not None:
                    self.proc = launch_game(self.port, self.window)
                time.sleep(2)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(60)
        self.sock = s
        self.f = s.makefile("rb")          # 讀取要有緩衝，不然 readline 會一個位元組一個位元組讀，非常慢
        for k, v in (("frame_skip", self.frame_skip), ("time_scale", self.time_scale),
                     ("steps_per_frame", self.steps_per_frame), ("rays", self.N_RAYS),
                     ("map", 1 if self.obs_mode == "map" else 0),
                     ("all_layers", 1 if self.obs_mode == "map" else 0), ("map_size", self.map_size),
                     ("map_cell", self.map_cell), ("tip_rays", self.tip_rays)):
            assert self._cmd(f"CONFIG {k} {v}") == "OK"
        self.info_line = self._cmd("INFO")

    def _cmd(self, line):
        self.sock.sendall((line + "\n").encode())
        return self.f.readline().decode().strip()

    def _close_conn(self):
        try:
            if self.sock:
                self.sock.close()
        except OSError:
            pass
        self.sock = self.f = None

    # ------------------------------------------------------------ 觀察值
    def _parse(self, line):
        if not line.startswith("OBS"):
            raise ConnectionError(f"遊戲回傳了奇怪的東西：{line[:80]}")
        v = np.array(line.split()[1:], dtype=np.float64)
        raw = dict(body_x=v[0], body_y=v[1], vx=v[2], vy=v[3], angle=v[4], angvel=v[5],
                   hinge=v[6], hinge_speed=v[7], slider=v[8], slider_speed=v[9],
                   tip_dx=v[10], tip_dy=v[11], touch=v[12], progress=v[13], time=v[14])
        rays = v[N_BASE:]          # 身體探測線（＋小地圖＋鎚頭探測線，如果是 map 模式）
        return raw, rays

    def _obs(self, raw, rays):
        a, h = math.radians(raw["angle"]), math.radians(raw["hinge"])
        o = [
            raw["progress"] / 100.0, (raw["body_y"] - self.start_y) / 50.0,
            raw["vx"] / 10.0, raw["vy"] / 10.0,
            math.sin(a), math.cos(a), raw["angvel"] / 360.0,
            math.sin(h), math.cos(h), raw["hinge_speed"] / 360.0,
            raw["slider"], raw["slider_speed"] / 5.0,
            raw["tip_dx"] / 3.0, raw["tip_dy"] / 3.0, raw["touch"],
            raw["time"] / self.episode_seconds,
        ]
        return np.concatenate([np.asarray(o), rays]).astype(np.float32)

    def _info(self, raw):
        return dict(progress=raw["progress"], best=self.best, height=raw["body_y"] - self.start_y,
                    time=raw["time"], falls=self.falls, start=self.start_kind,
                    start_progress=self.start_progress)

    # ------------------------------------------------------------ 起點庫
    def _maybe_archive(self, raw):
        p = raw["progress"]
        if self.mid_start_prob <= 0 or p < self.archive_min:
            return
        # 只存「連續 0.5 秒都很慢」的狀態。只看一瞬間的速度不夠：跳到最高點時速度也會接近 0，
        # 之前就因此存了一堆半空中的狀態（載入後 2 秒掉 7 公尺）。
        if math.hypot(raw["vx"], raw["vy"]) > 0.5:
            self._still_steps = 0
            return
        self._still_steps += 1
        if self._still_steps < 15:
            return
        cell = int(p // self.archive_bucket)
        if cell in self._cells_saved_this_ep:
            return
        self._cells_saved_this_ep.add(cell)
        reply = self._cmd("SAVESTATE")
        if not reply.startswith("STATE "):
            return
        lst = self.archive.setdefault(cell, [])
        item = (round(p, 2), reply[6:])
        if len(lst) < 10:
            lst.append(item)
        else:
            lst[random.randrange(len(lst))] = item       # 滿了就隨機換掉一個，保持多樣
        self._archive_added += 1
        if self.archive_path and self._archive_added % 20 == 0:
            self.save_archive()

    def save_archive(self):
        if self.archive_path:
            self.archive_path.parent.mkdir(parents=True, exist_ok=True)
            self.archive_path.write_text(json.dumps({str(k): v for k, v in self.archive.items()}), encoding="utf-8")

    def _pick_start(self):
        """回傳要從哪個狀態開始（base64），或 None 表示從山腳開始。"""
        if not self.archive or self.mid_start_prob <= 0 or random.random() >= self.mid_start_prob:
            return None
        cells = sorted(self.archive)[-self.archive_top:]
        return random.choice(self.archive[random.choice(cells)])[1]

    # ------------------------------------------------------------ Gym 介面
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        for attempt in range(3):
            try:
                if self.sock is None:
                    self._connect()
                state = (options or {}).get("state") or self._pick_start()
                if state:
                    raw, rays = self._parse(self._cmd(f"LOADSTATE {state}"))
                    self.start_kind = "mid"
                else:
                    raw, rays = self._parse(self._cmd("RESET"))
                    self.start_kind = "bottom"
                break
            except (OSError, ConnectionError, TimeoutError, AssertionError) as e:
                print(f"[埠 {self.port}] reset 失敗（{e}），重新連線")
                self._close_conn()
                if self.launch and self.proc is not None and self.proc.poll() is None and attempt == 1:
                    self.proc.kill()     # 第二次還失敗就重開遊戲
        else:
            raise RuntimeError(f"[埠 {self.port}] 重試 3 次還是失敗")
        if self.start_kind == "bottom":
            self.start_y = raw["body_y"]          # 高度一律相對於山腳
        elif self.start_y is None:
            self.start_y = BOTTOM_Y
        self.start_progress = raw["progress"]
        self.best = raw["progress"]
        self.stable_progress = raw["progress"]
        self.falls = 0
        self.last_raw = raw
        self._cells_saved_this_ep = set()
        self._still_steps = 0
        return self._obs(raw, rays), self._info(raw)

    def step(self, action):
        a_unit = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        a = a_unit * self.action_scale
        try:
            raw, rays = self._parse(self._cmd(f"STEP {a[0]:.5f} {a[1]:.5f}"))
        except (OSError, ConnectionError) as e:
            # 遊戲掛了：這局就當作被截斷，下一次 reset 會重連
            print(f"[埠 {self.port}] step 失敗（{e}），這局截斷")
            self._close_conn()
            filler = np.ones(self.observation_space.shape[0] - 16)
            return self._obs(self.last_raw, filler), 0.0, False, True, self._info(self.last_raw)
        self.last_raw = raw
        r = self.rcfg
        reward = -r.time_penalty - r.energy * float(np.sum(a_unit ** 2))
        p = raw["progress"]
        if p > self.best:
            reward += r.progress * (p - self.best)
            self.best = p
        speed = math.hypot(raw["vx"], raw["vy"])
        if speed < 0.5:                         # 停下來了：比上次站穩時退後多少
            drop = self.stable_progress - p
            if drop > r.fall_threshold:
                reward -= r.fall_penalty * drop
                self.falls += 1
            self.stable_progress = p
        truncated = raw["time"] >= self.episode_seconds
        self._maybe_archive(raw)
        return self._obs(raw, rays), float(reward), False, truncated, self._info(raw)

    def close(self):
        self.save_archive()
        self._close_conn()
        if self.launch and self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pass
