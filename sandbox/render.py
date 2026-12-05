"""用 pygame 把練習場畫出來（人玩模式和錄影都用這個）。

美術全部是原創的簡單幾何圖形。
"""

import math

import pygame
import pymunk

from .world import HammerWorld

SKY = (226, 236, 244)
TERRAIN = (92, 98, 108)
TERRAIN_EDGE = (60, 64, 72)
POT = (70, 80, 96)
TORSO = (214, 150, 92)
POLE = (120, 84, 52)
HEAD = (48, 52, 60)
CURSOR = (37, 125, 224)
GOAL = (0, 138, 23)
INK = (25, 25, 25)
INK2 = (102, 102, 102)


class Renderer:
    def __init__(self, size=(1280, 720), ppm=60.0, surface=None, font_size=20):
        self.w, self.h = size
        self.ppm = ppm                       # 每公尺幾個像素
        self.surface = surface or pygame.Surface(size)
        self.cam = None
        pygame.font.init()
        self.font = _font(font_size)
        self.font_big = _font(font_size * 2)
        self.line_h = int(font_size * 1.2)

    # 世界座標 → 螢幕座標
    def to_screen(self, p):
        return (int((p[0] - self.cam[0]) * self.ppm + self.w / 2),
                int(self.h / 2 - (p[1] - self.cam[1]) * self.ppm))

    def draw(self, world: HammerWorld, hud_lines=(), banner=None, best_height=None):
        s = self.surface
        target = (world.body.position.x, world.body.position.y + 1.0)
        if self.cam is None:
            self.cam = list(target)
        else:                                 # 鏡頭平滑跟隨
            self.cam[0] += (target[0] - self.cam[0]) * 0.12
            self.cam[1] += (target[1] - self.cam[1]) * 0.12
        s.fill(SKY)
        self._grid(s)

        # 最高紀錄線
        if best_height is not None:
            y = world.level.start[1] + best_height + world.cfg.pot_bottom
            sy = self.to_screen((0, y))[1]
            pygame.draw.line(s, (180, 190, 200), (0, sy), (self.w, sy), 1)

        # 地形
        for shape in world.terrain_shapes:
            pts = [self.to_screen(v) for v in shape.get_vertices()]
            pygame.draw.polygon(s, TERRAIN, pts)
            pygame.draw.polygon(s, TERRAIN_EDGE, pts, 2)

        # 終點旗
        gx, gy = world.level.goal_x, world.level.goal_y - 0.4
        base = self.to_screen((gx, gy))
        top = self.to_screen((gx, gy + 1.4))
        pygame.draw.line(s, INK, base, top, 3)
        pygame.draw.polygon(s, GOAL, [top, (top[0] + 30, top[1] + 10), (top[0], top[1] + 20)])

        # 身體
        b = world.body
        pot_shape, torso_shape = world.body_shapes
        # 先畫上半身，再畫甕蓋在前面，看起來像坐在甕裡
        pygame.draw.polygon(s, TORSO, [self.to_screen(b.local_to_world(v)) for v in torso_shape.get_vertices()])
        pygame.draw.polygon(s, POT, [self.to_screen(b.local_to_world(v)) for v in pot_shape.get_vertices()])
        head_c = self.to_screen(b.local_to_world((0, world.cfg.pot_top - 0.1 + world.cfg.torso_h + 0.18)))
        pygame.draw.circle(s, TORSO, head_c, int(0.2 * self.ppm))

        # 鎚子
        hm = world.hammer
        pole, head = world.hammer_shapes
        pygame.draw.line(s, POLE, self.to_screen(hm.local_to_world(pole.a)),
                         self.to_screen(hm.local_to_world(pole.b)), max(2, int(0.1 * self.ppm)))
        pygame.draw.polygon(s, HEAD, [self.to_screen(hm.local_to_world(v)) for v in head.get_vertices()])
        # 手臂：肩膀到握把
        pygame.draw.line(s, TORSO, self.to_screen(world.pivot),
                         self.to_screen(hm.local_to_world((-0.6, 0))), 5)

        # 游標
        pygame.draw.circle(s, CURSOR, self.to_screen(world.cursor), 7, 2)

        # 文字
        y = 10
        for line in hud_lines:
            s.blit(self.font.render(line, True, INK), (12, y))
            y += self.line_h
        if banner:
            img = self.font_big.render(banner, True, (255, 255, 255))
            pad = self.line_h // 2
            box = pygame.Surface((img.get_width() + pad * 2, img.get_height() + pad), pygame.SRCALPHA)
            box.fill((25, 25, 25, 200))
            bx = self.w / 2 - box.get_width() / 2
            by = self.h * 0.22 - box.get_height() / 2
            s.blit(box, (bx, by))
            s.blit(img, (bx + pad, by + pad // 2))
        return s

    def _grid(self, s):
        # 每公尺一條淡格線，讓人看得出移動與高度
        x0 = math.floor(self.cam[0] - self.w / 2 / self.ppm)
        x1 = math.ceil(self.cam[0] + self.w / 2 / self.ppm)
        y0 = math.floor(self.cam[1] - self.h / 2 / self.ppm)
        y1 = math.ceil(self.cam[1] + self.h / 2 / self.ppm)
        for x in range(x0, x1 + 1):
            sx = self.to_screen((x, 0))[0]
            pygame.draw.line(s, (212, 224, 234), (sx, 0), (sx, self.h))
        for yv in range(y0, y1 + 1):
            sy = self.to_screen((0, yv))[1]
            pygame.draw.line(s, (212, 224, 234), (0, sy), (self.w, sy))


def _font(size):
    for name in ("microsoftjhenghei", "microsoftjhengheiui", "mingliu", "arialunicode"):
        path = pygame.font.match_font(name)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)
