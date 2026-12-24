import argparse
import math
import sys
import time
import xml.etree.ElementTree as E
import numpy as np
from drone_config import *
from localization import MotionFilter, GridMap, LidarOdometry, HeightFilter, level_scan, wrap
from autopilot import Autopilot
from search_planner import lookup

LAG = 0.45


def load(path):
    walls = []
    dolls = []
    start = None
    for m in E.parse(path).iter("model"):
        n = m.get("name")
        p = list(map(float, (m.findtext("pose") or "0 0 0 0 0 0").split()))
        if n in ("airmouse_car", "airmouse_drone"):
            start = p[:2]
            continue
        if "survivor_dummy" in n:
            dolls.append(p[:2])
            walls.append((p[0] - 0.2, p[0] + 0.2, p[1] - 0.2, p[1] + 0.2))
            continue
        if n in ("floor", "home_pad") or "room_floor" in n:
            continue
        s = list(map(float, m.find(".//box/size").text.split()))
        c, q = abs(math.cos(p[5])), abs(math.sin(p[5]))
        w, h = s[0] * c + s[1] * q, s[0] * q + s[1] * c
        walls.append((p[0] - w / 2, p[0] + w / 2, p[1] - h / 2, p[1] + h / 2))
    return np.array(walls) - np.array([start[0], start[0], start[1], start[1]]), [
        (x - start[0], y - start[1]) for x, y in dolls
    ]


def cast(walls, x, y, a):
    c, s = np.cos(a), np.sin(a)
    c = np.where(np.abs(c) < 1e-9, 1e-9, c)
    s = np.where(np.abs(s) < 1e-9, 1e-9, s)
    x1, x2 = (walls[:, 0] - x)[None] / c[:, None], (walls[:, 1] - x)[None] / c[:, None]
    y1, y2 = (walls[:, 2] - y)[None] / s[:, None], (walls[:, 3] - y)[None] / s[:, None]
    lo = np.maximum(np.minimum(x1, x2), np.minimum(y1, y2))
    hi = np.minimum(np.maximum(x1, x2), np.maximum(y1, y2))
    return np.where((hi >= lo) & (lo > 0), lo, np.inf).min(1)


def gap(walls, p):
    c, s = math.cos(p[2]), math.sin(p[2])
    best = 9.0
    for a in (-MOTOR_XY, MOTOR_XY):
        for b in (-MOTOR_XY, MOTOR_XY):
            x, y = p[0] + c * a - s * b, p[1] + s * a + c * b
            d = (
                np.hypot(
                    np.maximum(np.maximum(walls[:, 0] - x, x - walls[:, 1]), 0),
                    np.maximum(np.maximum(walls[:, 2] - y, y - walls[:, 3]), 0),
                ).min()
                - PROP_R
                - GUARD
            )
            best = min(best, d)
    return best


class World:
    def __init__(self, walls, dolls, seed=0, drift=0.08):
        self.rng = np.random.default_rng(seed)
        self.walls = walls
        self.dolls = dolls
        self.p = np.zeros(3)
        self.v = np.zeros(2)
        self.w = 0.0
        self.z = REST_Z
        self.vz = 0.0
        self.bias = np.zeros(2)
        self.acc = np.zeros(2)
        self.queue = []
        self.drift = drift
        self.gyro = 0.0
        self.gyro_bias = 0.004
        self.angles = np.arange(500) * 2 * math.pi / 500 - math.pi
        self.min_gap = 9.0
        self.touches = 0
        self.touching = False
        self.metres = 0.0

    def move(self, cmd, dt):
        self.queue.append(cmd)
        cmd = self.queue.pop(0) if len(self.queue) > 3 else (0, 0, 0, 0, cmd[4])
        vx, vy, vz, w, armed = cmd
        self.bias += -self.bias * dt / 8 + self.rng.normal(0, self.drift * math.sqrt(2 * dt / 8), 2)
        c, s = math.cos(self.p[2]), math.sin(self.p[2])
        want = np.array([c * vx - s * vy, s * vx + c * vy]) + self.bias if armed else np.zeros(2)
        if self.z < REST_Z + 0.02:
            want = np.zeros(2)
        a = np.clip((want - self.v) / LAG, -1.5, 1.5)
        self.acc += (a - self.acc) * min(1, dt / 0.12)
        self.v += self.acc * dt
        self.w += (w - self.w) * min(1, dt / 0.15)
        self.vz += (vz - self.vz) * min(1, dt / 0.25)
        if self.z < REST_Z + 0.02:
            self.v[:] = 0
            self.acc[:] = 0
        self.p[:2] += self.v * dt
        self.p[2] = wrap(self.p[2] + self.w * dt)
        self.z = max(REST_Z, self.z + self.vz * dt)
        self.metres += math.hypot(*self.v) * dt
        self.gyro += (self.w + self.gyro_bias) * dt + self.rng.normal(0, 0.0006)
        g = gap(self.walls, self.p)
        self.min_gap = min(self.min_gap, g)
        if g <= 0 and not self.touching:
            self.touches += 1
        self.touching = g <= 0

    def tilt(self):
        c, s = math.cos(self.p[2]), math.sin(self.p[2])
        ax, ay = c * self.acc[0] + s * self.acc[1], -s * self.acc[0] + c * self.acc[1]
        return -ay / 9.81, ax / 9.81

    def scan(self):
        r = cast(self.walls, self.p[0], self.p[1], self.angles + self.p[2])
        r = r + self.rng.normal(0, 0.015, len(r))
        roll, pitch = self.tilt()
        z = (
            self.z
            + LIDAR_Z
            + r * (-np.sin(pitch) * np.cos(self.angles) + np.sin(roll) * np.sin(self.angles))
        )
        floor = (self.z + LIDAR_Z) / np.maximum(
            1e-6, -(-np.sin(pitch) * np.cos(self.angles) + np.sin(roll) * np.sin(self.angles))
        )
        r = np.where(z < 0, np.where(floor > 0, floor, r), r)
        r = np.where((z > 1.3) | (r > 12), np.inf, r)
        r[self.rng.random(len(r)) < 0.02] = np.inf
        return r

    def range_down(self):
        roll, pitch = self.tilt()
        c = math.cos(roll) * math.cos(pitch)
        return max(
            0.06,
            (self.z + TFMINI_Z * c - TFMINI_X * math.sin(pitch)) / c + self.rng.normal(0, 0.015),
        )


def fly(path, seed=0, limit=1700.0, drift=0.08, events=None, verbose=False):
    walls, dolls = load(path)
    w = World(walls, dolls, seed, drift)
    odo = LidarOdometry()
    mf = MotionFilter()
    hf = HeightFilter()
    ap = Autopilot()
    dt = 0.05
    gm = GridMap()
    m = None
    pts = None
    found = []
    t = 0.0
    k = 0
    z = REST_Z
    gy = 0.0
    good = -9.0
    err = 0.0
    seen = {}
    log = 0
    while t < limit and ap.state != "done":
        mf.predict(t, w.acc + w.rng.normal(0, 0.12, 2) + (0.06, -0.04))
        if k % 2 == 0:
            roll, pitch = w.tilt()
            r = w.scan()
            z = hf.update(t, w.range_down(), roll, pitch, w.vz) or z
            pts = level_scan(r, w.angles, roll, pitch, z)
            ok = odo.update(t, pts, w.gyro - gy)
            gy = w.gyro
            if ok:
                good = t
                mf.correct(t, odo.pose[:2])
            if ok and (k % 6 == 0 or k < 40):
                gm.add(odo.pose, pts)
            if ok and (k % 12 == 0 or m is None):
                m = gm.grid()
        pose = (*mf.p, wrap(odo.pose[2] + w.gyro - gy))
        err = max(err, math.dist(pose[:2], w.p[:2]))
        if k % 5 == 0 and m is not None and ap.state in ("fly", "look", "choose"):
            ap.coverage.mark(*m, pose)
            for i, (x, y) in enumerate(dolls):
                if i in [f["i"] for f in found]:
                    continue
                d = math.dist((x, y), w.p[:2])
                a = math.atan2(y - w.p[1], x - w.p[0])
                if (
                    d > 5
                    or abs(wrap(a - w.p[2])) > 0.6
                    or cast(walls, w.p[0], w.p[1], np.array([a]))[0] < d - 0.32
                ):
                    continue

                b = wrap(a - w.p[2]) + pose[2]
                q = (pose[0] + d * math.cos(b), pose[1] + d * math.sin(b))
                if d < 2.1 and math.hypot(*w.v) < 0.30:
                    seen[i] = seen.get(i, 0) + 1
                    if seen[i] >= 4:
                        found.append(dict(i=i, id=len(found) + 1, x=q[0], y=q[1], confidence=0.95))
                        continue
                ap.leads.add(
                    [
                        dict(
                            x=q[0] + w.rng.normal(0, 0.06 * d),
                            y=q[1] + w.rng.normal(0, 0.06 * d),
                            confidence=0.94,
                            fused=True,
                        )
                    ]
                    * 2,
                    t,
                    pose[:2],
                )
        s = dict(
            t=t,
            pose=pose,
            z=z,
            vel=mf.v.copy(),
            points=pts,
            map=m,
            count=len(found),
            report=found,
            healthy=t - good < 0.4,
            battery=max(0.0, 1 - t / 983.0),
            link=True,
            abort=False,
        )
        if events:
            events(t, s, w)
        cmd = ap.step(s)
        w.move(cmd, dt)
        t += dt
        k += 1
        while verbose and log < len(ap.log):
            print(
                f"{ap.log[log][0]:6.1f}s ({w.p[0]:.1f},{w.p[1]:.1f}) gap {w.min_gap:.2f} {ap.log[log][1]}",
                flush=True,
            )
            log += 1
    return dict(
        mode=ap.mode,
        state=ap.state,
        found=len(found),
        time=ap.elapsed(),
        metres=w.metres,
        min_gap=w.min_gap,
        touches=w.touches,
        pos_err=err,
        land_err=math.dist(w.p[:2], (0, 0)),
        nudges=ap.nudges,
        detail=ap.detail,
        ap=ap,
        world=w,
        found_err=max([math.dist((f["x"], f["y"]), dolls[f["i"]]) for f in found], default=0),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arena")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-v", action="store_true")
    a = p.parse_args()
    T = time.time()
    r = fly(a.arena, a.seed, verbose=a.v)
    print(
        f"{a.arena.split('/')[-1]}: {r['found']}/6 {r['mode']} {int(r['time']) // 60}:{int(r['time']) % 60:02} {r['metres']:.0f} m | wall touches {r['touches']}, smallest gap {r['min_gap'] * 100:.0f} cm | position error max {r['pos_err'] * 100:.0f} cm, survivors {r['found_err'] * 100:.0f} cm, landing {r['land_err'] * 100:.0f} cm | nudges {r['nudges']} ({time.time() - T:.0f}s to run)",
        flush=True,
    )
