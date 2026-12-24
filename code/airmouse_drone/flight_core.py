import math
import cv2
import numpy as np
from drone_config import *
from search_planner import cell, lookup, reachable


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def costmap(grid, res, radius, extent=0.85, scale=4.0):
    d = (
        cv2.distanceTransform((grid < 65).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        * res
    )
    c = np.zeros(grid.shape, np.int16)
    soft = d <= extent
    c[soft] = (98 * np.exp(-scale * (d[soft] - radius))).clip(0, 98)
    c[d <= radius] = 99
    c[grid >= 65] = 100
    c[(grid < 0) & (d > radius)] = -1
    return c


def plan(cost, origin, res, start, goal):
    dist = reachable(cost, origin, res, start)
    y, x = cell(goal, origin, res)
    h, w = dist.shape
    k = int(0.45 / res)
    near = [
        (math.hypot(a - y, b - x), a, b)
        for a in range(max(0, y - k), min(h, y + k + 1))
        for b in range(max(0, x - k), min(w, x + k + 1))
        if np.isfinite(dist[a, b])
    ]
    if not near:
        return None
    off, y, x = min(near)
    p = []
    while True:
        p.append((origin[0] + (x + 0.5) * res, origin[1] + (y + 0.5) * res))
        if dist[y, x] <= 0:
            break
        weight = res * (1 + max(0, cost[y, x]) * 0.015)
        y, x = min(
            (
                (dist[y + a, x + b] + math.hypot(a, b) * weight, y + a, x + b)
                for a in (-1, 0, 1)
                for b in (-1, 0, 1)
                if (a or b) and 0 <= y + a < h and 0 <= x + b < w
            )
        )[1:]
    p = p[::-1]
    if off < 1.5:
        p[-1] = tuple(goal[:2])
    p[0] = tuple(start[:2])
    out = [p[0]]
    i = 0
    while i < len(p) - 1:
        j = i + 1
        for m in range(min(len(p) - 1, i + 25), i + 1, -1):
            t = np.linspace(0, 1, max(3, int(math.dist(p[i], p[m]) / (res * 0.5))))
            line = lookup(
                cost,
                origin,
                res,
                p[i][0] + t * (p[m][0] - p[i][0]),
                p[i][1] + t * (p[m][1] - p[i][1]),
                100,
            )
            worst = max(int(lookup(cost, origin, res, q[0], q[1], 100)) for q in p[i : m + 1])
            if (line >= 0).all() and line.max() <= min(98, worst + 4):
                j = m
                break
        out.append(p[j])
        i = j
    return out


GAIN, COAST_FROM, AHEAD = 0.8, 0.2, 0.3


def shield(v, points, radius=RADIUS, margin=MARGIN, gain=None, moving=None):
    v = np.array(v, float)
    gain = GAIN if gain is None else gain
    if points is None or not len(points):
        return v
    r = np.hypot(points[:, 0], points[:, 1])
    k = ((np.arctan2(points[:, 1], points[:, 0]) + math.pi) / (2 * math.pi) * 48).astype(int) % 48
    N = []
    B = []
    for s in np.unique(k[r < radius + 1.2]):
        i = np.flatnonzero(k == s)
        i = i[r[i].argmin()]
        u = points[i] / r[i]
        coast = 0.0 if moving is None else max(0.0, float(u @ moving) - COAST_FROM) * LAG * 0.8
        N.append(u)
        B.append(max(-0.25, gain * (r[i] - radius - margin - coast)))
    for _ in range(25):
        worst = 0.0
        for n, b in sorted(zip(N, B), key=lambda q: q[1]):
            e = n @ v - b
            if e > 1e-3:
                v -= n * e * 0.8
                worst = max(worst, e)
        if worst < 5e-3:
            break
    s = math.hypot(*v)
    return v * min(1.0, V_MAX / s) if s else v


class Follower:
    def __init__(self, path, heading):
        self.p = np.array(path if len(path) > 1 else [path[0], path[0]], float)
        d = np.hypot(*np.diff(self.p, axis=0).T)
        self.s = np.r_[0, np.cumsum(d)]
        self.heading = heading
        self.at = 0.0
        self.remaining = float(self.s[-1])

    def point(self, s):
        return np.array([np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])])

    def step(self, pose, vmax=V_MAX, vel=(0.0, 0.0)):
        q = np.array(pose[:2])
        S = np.arange(self.at, min(self.at + 1.2, self.s[-1]) + 0.02, 0.04).clip(0, self.s[-1])
        P = np.c_[np.interp(S, self.s, self.p[:, 0]), np.interp(S, self.s, self.p[:, 1])]
        self.at = float(S[np.hypot(*(P - q).T).argmin()])
        self.remaining = float(self.s[-1] - self.at)
        end = math.dist(q, self.p[-1])
        left = max(self.remaining, end)

        q = q + np.array(vel) * LAG * AHEAD
        a = self.point(self.at + 0.40 + 0.35 * math.hypot(*vel)) - q
        far = self.point(self.at + 0.80) - self.point(self.at + 0.05)
        travel = left > 0.45 and math.hypot(*far) > 0.15
        want = math.atan2(far[1], far[0]) if travel else self.heading
        e = wrap(want - pose[2])
        bend = self.point(self.at + 0.9) - self.point(self.at + 0.45)
        turn = (
            0.0
            if math.hypot(*bend) < 0.05 or math.hypot(*a) < 0.05
            else abs(wrap(math.atan2(bend[1], bend[0]) - math.atan2(a[1], a[0])))
        )
        speed = min(vmax, 1.1 * left, math.sqrt(0.7 * left)) * max(0.4, 1 - 0.45 * turn)
        if travel:
            speed *= max(0.12, math.cos(min(1.5, abs(e))))
        n = math.hypot(*a)
        v = a / n * min(speed, 1.3 * n if left < 0.4 else speed) if n > 0.01 else np.zeros(2)
        return (
            v,
            float(np.clip(1.3 * e, -YAW_RATE, YAW_RATE)),
            end < 0.13 and abs(wrap(self.heading - pose[2])) < 0.10,
        )
