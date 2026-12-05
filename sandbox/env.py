"""練習場的 Gymnasium 環境：AI 用的介面。

設計（PLAN.md 決定總表）：
- AI 看到什麼：身體與鎚子的數值狀態 + 周圍地形的探測線
- AI 怎麼操作：連續的「滑鼠移動量」(dx, dy)，跟人玩走同一條路 world.step(delta)
- 獎勵：突破這一局最高紀錄才給分 + 一點時間懲罰 + 可關掉的掉落扣分
- 物理每秒 120 步；AI 每 frame_skip 步做一次決定（預設 4 → 每秒 30 次）

之後換成真遊戲（B 階段）時，只要換掉底層的 HammerWorld，這個介面不變。
"""

import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import PhysicsConfig
from .levels import LEVELS
from .world import HammerWorld, wrap_angle


@dataclass
class RewardConfig:
    progress: float = 10.0         # 每突破最高紀錄 1 公尺給幾分
    time_penalty: float = 0.002    # 每次決定扣一點，鼓勵快一點
    fall_penalty: float = 2.0      # 每摔下 1 公尺扣幾分；設 0 就關掉（AI 太不敢冒險時用）
    fall_threshold: float = 0.5    # 落差小於這個不算摔
    goal_bonus: float = 50.0       # 過關獎勵
    out_of_bounds: float = -20.0   # 掉出地圖


class HammerClimbEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 30}

    N_RAYS = 16
    RAY_LEN = 6.0

    def __init__(self, level: int = 0, frame_skip: int = 4, action_scale: float = 0.25,
                 reward: RewardConfig | None = None, physics: PhysicsConfig | None = None,
                 render_mode: str | None = None, start_jitter: float = 1.0):
        """
        level         關卡編號
        frame_skip    AI 每做一次決定，物理跑幾步
        action_scale  動作 ±1 對應這次決定游標最多移動幾公尺（真遊戲測試：假滑鼠 1 左右剛好）
        """
        super().__init__()
        self.level_idx = level
        self.frame_skip = frame_skip
        self.action_scale = action_scale
        self.rcfg = reward or RewardConfig()
        self.pcfg = physics or PhysicsConfig()
        self.render_mode = render_mode
        self.start_jitter = start_jitter
        self._renderer = None
        self._window = None

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        n_obs = 16 + self.N_RAYS
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)
        self.world: HammerWorld | None = None

    # ------------------------------------------------------------------
    def _obs(self):
        w = self.world
        b = w.body
        lv = w.level
        pivot = w.pivot
        cur_off = w.cursor - pivot
        rel_angle = wrap_angle(w.arm.angle - b.angle)
        o = [
            # 身體：在關卡中的位置（相對起點）、速度、傾斜、轉速
            (b.position.x - lv.start[0]) / 20.0, w.height / 20.0,
            b.velocity.x / 10.0, b.velocity.y / 10.0,
            math.sin(b.angle), math.cos(b.angle), b.angular_velocity / 10.0,
            # 鎚子：相對身體的方向（用 sin/cos，避免角度跳變）、伸長量、轉速
            math.sin(rel_angle), math.cos(rel_angle),
            (w.reach - w.cfg.reach_min) / (w.cfg.reach_max - w.cfg.reach_min),
            (w.arm.angular_velocity - b.angular_velocity) / 10.0,
            # 游標相對肩膀
            cur_off.x / w.cfg.reach_max, cur_off.y / w.cfg.reach_max,
            # 鎚頭是否碰到地形
            1.0 if w.head_touching() else 0.0,
            # 離終點還多遠
            (lv.goal_x - b.position.x) / 20.0, (lv.goal_y - b.position.y) / 20.0,
        ]
        o += w.raycast(self.N_RAYS, self.RAY_LEN)
        return np.asarray(o, dtype=np.float32)

    def _info(self):
        return dict(height=self.world.height, best=self.best, time=self.world.time,
                    falls=self.falls, reached_goal=self.world.reached_goal(),
                    level=getattr(self, "current_level", self.level_idx))

    # ------------------------------------------------------------------
    def set_curriculum(self, level: int, review_prob: float = 0.0):
        """課程式學習：之後的每一局用 level 這關；有 review_prob 的機率改玩之前過的關（複習，避免忘記）。"""
        self.level_idx = level
        self.review_prob = review_prob

    def _pick_level(self):
        rp = getattr(self, "review_prob", 0.0)
        if self.level_idx > 0 and rp > 0 and self.np_random.random() < rp:
            return int(self.np_random.integers(0, self.level_idx))
        return self.level_idx

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        level = (options or {}).get("level", self._pick_level())
        self.current_level = level
        # 起點和鎚子方向加一點隨機（start_jitter=0 時完全固定）
        j = self.start_jitter
        dx = float(self.np_random.uniform(-0.5, 0.5)) * j
        arm = 0.3 + float(self.np_random.uniform(-0.6, 0.9)) * j   # 不要讓鎚頭一開始插進地面
        self.world = HammerWorld(LEVELS[level], self.pcfg, start_dx=dx, arm_angle=arm)
        self.best = 0.0
        self.stable_height = 0.0   # 上一次「站穩」時的高度，用來算摔了多少
        self.falls = 0
        self.steps = 0
        self.max_steps = int(LEVELS[level].max_seconds / (self.pcfg.dt * self.frame_skip))
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) * self.action_scale
        d = (a[0] / self.frame_skip, a[1] / self.frame_skip)
        for _ in range(self.frame_skip):
            self.world.step(d)
        self.steps += 1
        w = self.world
        r = self.rcfg
        reward = -r.time_penalty

        # 1) 突破最高紀錄才給分
        h = w.height
        if h > self.best:
            reward += r.progress * (h - self.best)
            self.best = h

        # 2) 摔落扣分：身體停下來時，比上一次站穩的高度低了多少
        if w.body.velocity.length < 0.3:
            drop = self.stable_height - h
            if drop > r.fall_threshold:
                reward -= r.fall_penalty * drop
                self.falls += 1
            self.stable_height = h

        terminated = False
        if w.reached_goal():
            reward += r.goal_bonus
            terminated = True
        elif w.out_of_bounds():
            reward += r.out_of_bounds
            terminated = True
        truncated = self.steps >= self.max_steps

        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, self._info()

    # ------------------------------------------------------------------
    def render(self):
        import pygame
        from .render import Renderer
        if self._renderer is None:
            pygame.init()
            if self.render_mode == "human":
                self._window = pygame.display.set_mode((960, 540))
                self._renderer = Renderer(size=(960, 540), ppm=50, surface=self._window)
            else:
                self._renderer = Renderer(size=(640, 360), ppm=36)
        hud = [f"{self.world.level.name}  {self.world.time:5.1f}s",
               f"高度 {self.world.height:.2f}  最高 {self.best:.2f}"]
        surf = self._renderer.draw(self.world, hud, best_height=self.best)
        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            return None
        return np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2))

    def close(self):
        if self._window is not None:
            import pygame
            pygame.display.quit()
            self._window = None
