"""人用滑鼠自己玩練習場，用來確認手感。

用法（在專案資料夾）：
    python -m sandbox.play            # 從 L0 開始
    python -m sandbox.play --level 3

操作：
    滑鼠移動     移動游標（鎚頭會被拉向游標）
    R            重來這一關
    0~5          換關卡
    S / L        存檔 / 讀檔（練習用）
    + / -        調滑鼠靈敏度
    Esc          離開

滑鼠移動量會跟 AI 的動作走「同一條路」：都是 world.step(cursor_delta)。
"""

import argparse
import copy

import pygame

from .levels import LEVELS
from .render import Renderer
from .world import HammerWorld


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--sens", type=float, default=0.012, help="每個像素的滑鼠移動 = 幾公尺")
    args = ap.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((1280, 720))
    pygame.display.set_caption("hammer-climb-rl 練習場")
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)
    clock = pygame.time.Clock()
    renderer = Renderer(surface=screen)

    level_idx = args.level
    sens = args.sens

    def new_world(i):
        return HammerWorld(LEVELS[i])

    world = new_world(level_idx)
    best = 0.0
    finished_at = None
    saved = None
    banner, banner_until = None, 0.0
    pygame.mouse.get_rel()
    acc = 0.0

    running = True
    while running:
        frame_dt = clock.tick(60) / 1000.0
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_r:
                    world, best, finished_at = new_world(level_idx), 0.0, None
                    renderer.cam = None
                elif pygame.K_0 <= e.key <= pygame.K_9 and e.key - pygame.K_0 < len(LEVELS):
                    level_idx = e.key - pygame.K_0
                    world, best, finished_at = new_world(level_idx), 0.0, None
                    renderer.cam = None
                elif e.key == pygame.K_s:
                    saved = copy.deepcopy(world)
                    banner, banner_until = "已存檔", world.time + 1.0
                elif e.key == pygame.K_l and saved is not None:
                    world = copy.deepcopy(saved)
                    banner, banner_until = "已讀檔", world.time + 1.0
                elif e.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    sens *= 1.2
                elif e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    sens /= 1.2

        # 滑鼠位移（像素）→ 公尺；螢幕 y 往下是正，世界 y 往上是正
        mx, my = pygame.mouse.get_rel()
        delta = (mx * sens, -my * sens)

        # 固定物理步長：這一格畫面經過的時間要跑幾個物理步，滑鼠位移平均分給它們
        acc += min(frame_dt, 0.1)
        n = int(acc / world.cfg.dt)
        acc -= n * world.cfg.dt
        if n > 0:
            d = (delta[0] / n, delta[1] / n)
            for _ in range(n):
                world.step(d)

        best = max(best, world.height)
        if finished_at is None and world.reached_goal():
            finished_at = world.time
        if world.out_of_bounds():
            world, best, finished_at = new_world(level_idx), 0.0, None
            renderer.cam = None

        b = banner if banner and world.time < banner_until else None
        if finished_at is not None:
            b = f"過關！{finished_at:.1f} 秒"
        hud = [
            f"{world.level.name}　時間 {world.time:5.1f} 秒",
            f"高度 {world.height:5.2f} 公尺　最高 {best:5.2f}",
            f"靈敏度 {sens:.4f}（+/- 調整）",
            "R 重來　0~5 換關　S/L 存讀檔　Esc 離開",
        ]
        renderer.draw(world, hud, banner=b, best_height=best)
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
