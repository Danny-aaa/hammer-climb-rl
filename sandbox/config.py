"""練習場的物理與控制參數。

單位：長度＝公尺、質量＝公斤、時間＝秒。
數字是參考真遊戲測試讀到的值（物理每秒 120 步、身體約 52、鎚子伸到約 3 公尺）再憑手感調的，
之後會依試玩結果再改。
"""

from dataclasses import dataclass


@dataclass
class PhysicsConfig:
    def pot_vertices(self):
        """甕的外形（凸六邊形），逆時針。"""
        b, bw, mw, by, ow, t = (self.pot_bottom, self.pot_bottom_w / 2, self.pot_belly_w / 2,
                                self.pot_belly_y, self.pot_mouth_w / 2, self.pot_top)
        return [(-bw, -b), (bw, -b), (mw, by), (ow, t), (-ow, t), (-mw, by)]

    # ---- 世界 ----
    dt: float = 1 / 120          # 一個物理步的時間，和真遊戲一樣每秒 120 步
    gravity: float = -9.81
    iterations: int = 20         # 約束求解迭代次數，越大關節越「硬」但越慢

    # ---- 身體（鍋子＋人）----
    body_mass: float = 52.0
    # 甕：平底、肚子寬、口稍窄（身體座標原點在甕的中間）
    pot_bottom: float = 0.55     # 原點到甕底的距離
    pot_bottom_w: float = 0.70   # 甕底寬（平的）
    pot_belly_w: float = 1.10    # 甕肚最寬處
    pot_belly_y: float = -0.10   # 甕肚最寬處的高度
    pot_mouth_w: float = 0.80    # 甕口寬
    pot_top: float = 0.25        # 甕口高度
    torso_w: float = 0.45        # 上半身
    torso_h: float = 0.65
    pivot_y: float = 0.85        # 肩膀（鎚子轉軸）在身體座標的高度
    body_friction: float = 0.8
    max_tilt_deg: float = 15.0   # 身體最多傾斜幾度（真遊戲讀到的身體角度一直卡在 ±15°）
    upright_stiffness: float = 1200.0  # 把身體扶正的彈簧（N·m/弧度）
    upright_damping: float = 150.0     # 扶正彈簧的阻尼，避免來回晃

    # ---- 鎚子 ----
    hammer_mass: float = 7.0
    reach_min: float = 0.9       # 鎚頭離肩膀最近距離
    reach_max: float = 3.0       # 最遠距離（真遊戲約 3）
    pole_len: float = 2.4        # 鎚柄長度（從鎚頭往回）
    head_w: float = 0.22         # 鎚頭厚度
    head_h: float = 0.55         # 鎚頭長度（T 字的橫槓）
    head_friction: float = 1.2

    # ---- 馬達（把鎚頭拉向游標）----
    max_turn_speed: float = 7.0      # 鎚子最大轉速（弧度/秒）；太快會變成「甩鎚子飛起來」
    turn_gain: float = 18.0          # 角度差 → 轉速 的比例
    max_torque: float = 2200.0       # 轉動馬達最大力矩：身體重約 510 N，伸到 3 公尺要約 1530 N·m 才撐得住
    slide_gain: float = 4000.0       # 伸縮差 → 力 的比例（像彈簧）
    slide_damping: float = 250.0     # 伸縮阻尼（避免來回震）
    max_slide_force: float = 1100.0  # 伸縮最大力（約體重的 2 倍）

    # ---- 游標 ----
    # 游標是「世界座標」裡的一個點：人或 AI 每一步給它一個位移（就像滑鼠移動量）。
    # 游標離肩膀太遠時會被拉回到手臂長度內。
    cursor_clamp: float = 3.0
    # 游標用「牽繩」綁在鎚頭上，最多領先鎚頭這麼遠。
    # 鎚頭被地面擋住時，你再往地面裡推也只能多出這段距離的力，
    # 身體移動時游標也不會被拖著走，避免「不動滑鼠卻一直自己推」。（真遊戲也會把游標拉回鎚頭）
    cursor_leash: float = 0.6
    # 鎚頭碰到地形時，游標會在這段時間內慢慢回到鎚頭位置。
    # 意思是：要持續推，就得持續動滑鼠；手停下來，鎚子就「定住」不再出力推。
    cursor_relax_tau: float = 0.25
