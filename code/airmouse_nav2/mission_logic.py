import math
import numpy as np


def view_goal(grid, origin, res, robot, target):
    tx, ty = target
    rx, ry = robot
    options = []
    base = math.atan2(ry - ty, rx - tx)
    for d in (1.25, 1.05, 1.5, 1.8):
        for offset in (0.0, 0.20, -0.20, 0.4, -0.4, 0.7, -0.7, 1.0, -1.0, 1.57, -1.57, math.pi):
            a = base + offset
            x = tx + d * math.cos(a)
            y = ty + d * math.sin(a)
            ix = int(math.floor((x - origin[0]) / res))
            iy = int(math.floor((y - origin[1]) / res))
            if not (0 <= iy < grid.shape[0] and 0 <= ix < grid.shape[1]) or not (
                0 <= grid[iy, ix] < 70
            ):
                continue

            clear = True
            for t in np.arange(0.15, max(0.15, d - 0.32), max(res, 0.05)):
                px = x + t * (tx - x) / d
                py = y + t * (ty - y) / d
                cx = int(math.floor((px - origin[0]) / res))
                cy = int(math.floor((py - origin[1]) / res))
                if (
                    not (0 <= cy < grid.shape[0] and 0 <= cx < grid.shape[1])
                    or grid[cy, cx] < 0
                    or grid[cy, cx] >= 100
                ):
                    clear = False
                    break
            if clear:
                options.append(
                    (
                        math.dist((x, y), robot) + 0.25 * abs(offset) + 0.007 * grid[iy, ix],
                        x,
                        y,
                        math.atan2(ty - y, tx - x),
                    )
                )
    return min(options)[1:] if options else None


def survey_goal(grid, origin, res, robot, visited):
    stride = max(1, round(0.55 / res))
    choices = []
    for iy in range(0, grid.shape[0], stride):
        for ix in range(0, grid.shape[1], stride):
            if not 0 <= grid[iy, ix] < 45:
                continue
            x = origin[0] + (ix + 0.5) * res
            y = origin[1] + (iy + 0.5) * res
            if any(math.dist((x, y), p) < 1.1 for p in visited):
                continue
            d = math.dist((x, y), robot)
            if d < 0.35:
                continue
            choices.append((d + 0.012 * grid[iy, ix], x, y, math.atan2(y - robot[1], x - robot[0])))
    return min(choices)[1:] if choices else None
