"""練習場的物理世界：鍋子裡的人＋一把鎚子。

控制方式模仿真遊戲（步驟 0 讀遊戲程式看到的機制）：
1. 有一個看不見的「游標」，位置在世界座標裡。人或 AI 每一步給它一個位移（滑鼠移動量）。
2. 兩個馬達把鎚頭拉向游標：
   - 轉動馬達：讓鎚子的方向對準游標（像遊戲的 HingeJoint2D）
   - 伸縮馬達：讓鎚頭離肩膀的距離等於游標的距離（像遊戲的 SliderJoint2D）
3. 馬達的力氣有上限。鎚頭被地面擋住時，馬達的反作用力會推動身體——這就是「撐地爬山」的原理。

物體結構（pymunk）：
    body（鍋子+人，有碰撞形狀）
      └─ PivotJoint 在肩膀 ── arm（看不見的轉臂，沒有形狀）
             └─ GrooveJoint 沿轉臂滑動 + GearJoint 鎖住角度 ── hammer（鎚柄+鎚頭，有碰撞形狀）
"""

import math

import pymunk
from pymunk import Vec2d

from .config import PhysicsConfig
from .levels import Level

# 碰撞分類：玩家自己的零件互不碰撞，探測線只打地形
CAT_TERRAIN = 0b01
CAT_PLAYER = 0b10
PLAYER_GROUP = 1
TERRAIN_FILTER = pymunk.ShapeFilter(mask=CAT_TERRAIN)


def wrap_angle(a):
    """把角度換算到 -π ~ π（避免像真遊戲那樣累積成 -17244 度）。"""
    return (a + math.pi) % (2 * math.pi) - math.pi


class HammerWorld:
    def __init__(self, level: Level, cfg: PhysicsConfig | None = None,
                 start_dx: float = 0.0, arm_angle: float = 0.3):
        """start_dx：起點往右偏移幾公尺；arm_angle：鎚子一開始的方向（弧度）。
        這兩個給一點隨機，AI 才不會只背熟一條固定路線。"""
        self.cfg = cfg or PhysicsConfig()
        self.level = level
        self.start_dx = start_dx
        self.start_arm_angle = arm_angle
        self.space = pymunk.Space()
        self.space.gravity = (0, self.cfg.gravity)
        self.space.iterations = self.cfg.iterations
        self.time = 0.0
        self._build_terrain()
        self._build_player()

    # ------------------------------------------------------------ 建構
    def _build_terrain(self):
        sb = self.space.static_body
        self.terrain_shapes = []
        for pts in self.level.polys:
            s = pymunk.Poly(sb, pts)
            s.friction = 1.0
            s.filter = pymunk.ShapeFilter(categories=CAT_TERRAIN)
            self.terrain_shapes.append(s)
        self.space.add(*self.terrain_shapes)

    def _build_player(self):
        c = self.cfg
        pfilter = pymunk.ShapeFilter(group=PLAYER_GROUP, categories=CAT_PLAYER)
        sx, sy = self.level.start
        sx += self.start_dx
        origin = Vec2d(sx, sy + c.pot_bottom + 0.02)   # 身體座標原點＝甕的中間

        # --- 身體：甕（平底凸多邊形）+ 上半身（方塊）
        pot_verts = c.pot_vertices()
        pot_moment = pymunk.moment_for_poly(c.body_mass * 0.7, pot_verts)
        torso_cy = c.pot_top - 0.1 + c.torso_h / 2
        torso_moment = (pymunk.moment_for_box(c.body_mass * 0.3, (c.torso_w, c.torso_h))
                        + c.body_mass * 0.3 * torso_cy ** 2)
        self.body = pymunk.Body(c.body_mass, pot_moment + torso_moment)
        self.body.position = origin
        pot = pymunk.Poly(self.body, pot_verts)
        tw, th = c.torso_w / 2, c.torso_h / 2
        torso = pymunk.Poly(self.body, [(-tw, torso_cy - th), (tw, torso_cy - th),
                                        (tw, torso_cy + th), (-tw, torso_cy + th)])
        for s in (pot, torso):
            s.friction = c.body_friction
            s.filter = pfilter
        self.body_shapes = [pot, torso]
        self.space.add(self.body, pot, torso)
        # 身體傾斜限制（相對世界），模仿真遊戲的 ±15°
        tilt = math.radians(c.max_tilt_deg)
        self.space.add(pymunk.RotaryLimitJoint(self.space.static_body, self.body, -tilt, tilt))
        self.space.add(pymunk.DampedRotarySpring(self.space.static_body, self.body, 0.0,
                                                 c.upright_stiffness, c.upright_damping))

        # --- 轉臂（看不見，只用來承載「方向」）
        self.pivot_local = Vec2d(0, c.pivot_y)
        self.arm = pymunk.Body(1.0, 0.5)
        self.arm.position = origin + self.pivot_local
        self.arm.angle = self.start_arm_angle          # 預設 0.3：鎚子指向右前方偏上
        self.space.add(self.arm)
        self.space.add(pymunk.PivotJoint(self.body, self.arm, self.pivot_local, (0, 0)))
        self.turn_motor = pymunk.SimpleMotor(self.body, self.arm, 0.0)
        self.turn_motor.max_force = c.max_torque
        self.space.add(self.turn_motor)

        # --- 鎚子：原點在鎚頭，鎚柄往回延伸
        start_reach = 2.0
        self.hammer = pymunk.Body(c.hammer_mass,
                                  pymunk.moment_for_segment(c.hammer_mass, (-c.pole_len, 0), (0, 0), 0.05))
        self.hammer.angle = self.arm.angle
        self.hammer.position = self.arm.local_to_world((start_reach, 0))
        pole = pymunk.Segment(self.hammer, (-c.pole_len, 0), (0, 0), 0.05)
        hw, hh = c.head_w, c.head_h
        head = pymunk.Poly(self.hammer, [(-hw / 2, -hh / 2), (hw / 2, -hh / 2), (hw / 2, hh / 2), (-hw / 2, hh / 2)])
        pole.friction = 0.6
        head.friction = c.head_friction
        for s in (pole, head):
            s.filter = pfilter
        self.head_shape = head
        self.hammer_shapes = [pole, head]
        self.space.add(self.hammer, pole, head)
        self.space.add(pymunk.GrooveJoint(self.arm, self.hammer, (c.reach_min, 0), (c.reach_max, 0), (0, 0)))
        self.space.add(pymunk.GearJoint(self.arm, self.hammer, 0.0, 1.0))

        # --- 游標：一開始放在鎚頭上
        self.cursor = Vec2d(*self.hammer.position)

    # ------------------------------------------------------------ 狀態
    @property
    def pivot(self) -> Vec2d:
        return self.body.local_to_world(self.pivot_local)

    @property
    def tip(self) -> Vec2d:
        return self.hammer.position

    @property
    def reach(self) -> float:
        """鎚頭離肩膀的距離。"""
        return (self.tip - self.pivot).length

    @property
    def height(self) -> float:
        """身體（甕底）離起點地面的高度。"""
        return self.body.position.y - self.cfg.pot_bottom - 0.02 - self.level.start[1]

    def head_touching(self) -> bool:
        return any(q.shape in self.terrain_shapes for q in self.space.shape_query(self.head_shape))

    def raycast(self, n=16, length=6.0):
        """從身體中心往四周打 n 條探測線，回傳每條碰到地形的距離（0~1，1 表示沒碰到）。"""
        o = self.body.position
        out = []
        for i in range(n):
            a = 2 * math.pi * i / n
            end = o + Vec2d(math.cos(a), math.sin(a)) * length
            hit = self.space.segment_query_first(o, end, 0.0, TERRAIN_FILTER)
            out.append(hit.alpha if hit else 1.0)
        return out

    # ------------------------------------------------------------ 前進一步
    def step(self, cursor_delta=(0.0, 0.0)):
        """前進一個物理步。cursor_delta：這一步游標要移動多少（公尺），就是「滑鼠移動量」。"""
        c = self.cfg
        pivot = self.pivot

        # 1) 移動游標。牽繩只限制「你把游標推得多遠」：
        #    新位置離鎚頭超過牽繩、而且比原本更遠時，只推到牽繩長度（或維持原本的距離）。
        #    鎚頭自己移動時「不會」拖著游標走，否則鎚頭一滑，游標跟著跑，就會一直推下去。
        cur = self.cursor + Vec2d(*cursor_delta)
        old_lead = (self.cursor - self.tip).length
        lead = cur - self.tip
        if lead.length > c.cursor_leash and lead.length > old_lead:
            cur = self.tip + lead.scale_to_length(max(c.cursor_leash, old_lead))
        if self.head_touching():
            cur = cur + (self.tip - cur) * min(1.0, c.dt / c.cursor_relax_tau)
        off = cur - pivot
        if off.length > c.cursor_clamp:
            off = off.scale_to_length(c.cursor_clamp)
        self.cursor = pivot + off

        # 2) 轉動馬達：鎚子方向對準游標
        if off.length > 1e-3:
            target_angle = off.angle
            err = wrap_angle(target_angle - self.arm.angle)
            # 想要的是鎚子「在世界裡」的轉速；馬達管的是相對身體的轉速，所以扣掉身體自己的轉速
            w_world = max(-c.max_turn_speed, min(c.max_turn_speed, c.turn_gain * err))
            w_rel = w_world - self.body.angular_velocity
            # SimpleMotor 的 rate 是「負的相對角速度」（實測確認）
            self.turn_motor.rate = -w_rel

        # 3) 伸縮馬達：鎚頭距離等於游標距離（夾在 reach_min~reach_max）
        axis = Vec2d(1, 0).rotated(self.arm.angle)
        target_reach = max(c.reach_min, min(c.reach_max, off.length))
        cur_reach = (self.tip - pivot).dot(axis)
        rel_v = (self.hammer.velocity_at_world_point(self.tip) - self.body.velocity_at_world_point(pivot)).dot(axis)
        f = c.slide_gain * (target_reach - cur_reach) - c.slide_damping * rel_v
        f = max(-c.max_slide_force, min(c.max_slide_force, f))
        # 作用力推鎚子、反作用力推身體（從肩膀）
        self.hammer.apply_force_at_world_point(axis * f, self.tip)
        self.body.apply_force_at_world_point(-axis * f, pivot)

        self.space.step(c.dt)
        self.time += c.dt

    # ------------------------------------------------------------ 判斷
    def reached_goal(self) -> bool:
        p = self.body.position
        return p.x >= self.level.goal_x and p.y >= self.level.goal_y

    def out_of_bounds(self) -> bool:
        return self.body.position.y < self.level.kill_y
