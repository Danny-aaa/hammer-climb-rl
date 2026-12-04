"""練習場關卡（原創地形，由易到難）。

每一關由幾個「凸多邊形」組成（pymunk 的多邊形必須是凸的，凹的形狀就拆成幾塊）。
座標單位是公尺，地面高度 0，起點在 x=0。
過關條件：身體中心同時超過 goal_x 和 goal_y。
"""

from dataclasses import dataclass, field


def box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


@dataclass
class Level:
    name: str
    polys: list
    goal_x: float
    goal_y: float
    start: tuple = (0.0, 0.0)          # 身體「站在地上」時鍋底的位置
    kill_y: float = -6.0               # 掉到這以下算出界
    max_seconds: float = 60.0          # 一局最長時間（給 AI 用）
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _ground(x1=40):
    # 地面＋左邊一道牆（不讓它往回走）
    return [box(-8, -3, x1, 0), box(-8, 0, -3, 8)]


LEVELS = [
    Level(
        name="L0 小台階",
        polys=_ground() + [box(4, 0, 40, 0.6)],
        goal_x=5.0, goal_y=0.6 + 0.4,
        max_seconds=30,
        notes="0.6 公尺的台階，學會用鎚子撐地把自己往前推、翻上去。",
    ),
    Level(
        name="L1 高台階",
        polys=_ground() + [box(4, 0, 40, 1.5)],
        goal_x=5.0, goal_y=1.5 + 0.4,
        max_seconds=40,
        notes="1.5 公尺，比身體高，要撐起來才上得去。",
    ),
    Level(
        name="L2 階梯",
        polys=_ground() + [box(4, 0, 40, 0.8), box(6.5, 0.8, 40, 1.6),
                           box(9, 1.6, 40, 2.4), box(11.5, 2.4, 40, 3.2)],
        goal_x=12.5, goal_y=3.2 + 0.4,
        max_seconds=60,
        notes="四階，每階 0.8 公尺；要能連續做同一個動作。",
    ),
    Level(
        name="L3 高牆",
        polys=_ground() + [box(4, 0, 40, 2.6)],
        goal_x=5.0, goal_y=2.6 + 0.4,
        max_seconds=60,
        notes="2.6 公尺，鎚子要勾住牆頂把自己拉上去。",
    ),
    Level(
        name="L4 斜坡與懸空平台",
        polys=_ground() + [
            [(3, 0), (9, 0), (9, 2.5)],              # 斜坡（三角形）
            box(9, 0, 10, 2.5),                      # 斜坡頂的柱子
            box(11.2, 3.6, 18, 4.0),                 # 懸空平台：要從下面勾邊緣
        ],
        goal_x=12.0, goal_y=4.0 + 0.4,
        max_seconds=90,
        notes="爬上斜坡後，平台在頭頂斜前方、下面是空的，要勾住邊緣翻上去。",
    ),
    Level(
        name="L5 綜合",
        polys=_ground(60) + [
            [(3, 0), (8, 0), (8, 1.5)],              # 緩坡
            box(8, 0, 11, 1.5),
            box(11, 0, 13, 3.3),                     # 高牆
            box(13, 0, 15, 3.3),
            box(15, 0, 17, 4.1), box(17, 0, 19, 4.9),  # 兩階
            box(20.2, 6.3, 25, 6.7),                 # 懸空平台
            [(25, 6.3), (25, 6.7), (30, 9.0), (30, 6.3)],  # 平台接陡坡
            box(30, 6.3, 31, 9.0),
            box(31, 9.0, 40, 9.4),                   # 終點平台
        ],
        goal_x=31.5, goal_y=9.4 + 0.4,
        max_seconds=240,
        notes="把前面的動作串起來，總高度約 9.4 公尺。",
    ),
]


def get_level(i):
    return LEVELS[i]
