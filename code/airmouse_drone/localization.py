import math
import numpy as np
from drone_config import *


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def apply(pose, p):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.c_[pose[0] + c * p[:, 0] - s * p[:, 1], pose[1] + s * p[:, 0] + c * p[:, 1]]


def level_scan(ranges, angles, roll, pitch, height, rmin=0.05, rmax=12.0):
    r = np.asarray(ranges, float)
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    r = r[ok]
    a = np.asarray(angles)[ok]
    x, y, z = r * np.cos(a), r * np.sin(a), LIDAR_Z
    cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    X = cp * x + sp * (sr * y + cr * z)
    Y = cr * y - sr * z
    Z = -sp * x + cp * (sr * y + cr * z) + height
    keep = (Z > FLOOR_CUT) & (Z < WALL_TOP)
    return np.c_[X[keep], Y[keep]]


def normals(p, span=0.45, gap=0.35):
    n = len(p)
    out = np.zeros((n, 2))
    ok = np.zeros(n, bool)
    if n < 9:
        return out, ok
    K = 20
    e = np.vstack([p[-K:], p, p[:K]]) if n > K else None
    if e is None:
        return out, ok
    jump = np.r_[0, np.cumsum(np.hypot(*np.diff(e, axis=0).T) > gap)]
    c = np.vstack(
        [np.zeros(5), np.cumsum(np.c_[e, e[:, 0] ** 2, e[:, 1] ** 2, e[:, 0] * e[:, 1]], axis=0)]
    )
    at = np.arange(n) + K
    for k in (20, 14, 10, 7, 5, 3):
        a, b = at - k, at + k
        length = np.hypot(*(e[b] - e[a]).T)
        use = ~ok & (jump[a] == jump[b]) & (length > 0.12) & ((length < span * 1.6) | (k == 3))
        m = (c[b + 1] - c[a]) / (2 * k + 1)
        xx, yy, xy = m[:, 2] - m[:, 0] ** 2, m[:, 3] - m[:, 1] ** 2, m[:, 4] - m[:, 0] * m[:, 1]
        th = 0.5 * np.arctan2(2 * xy, xx - yy)
        small = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy**2)
        use &= np.sqrt(np.maximum(small, 0)) < 0.028
        out[use] = np.c_[-np.sin(th), np.cos(th)][use]
        ok |= use
    return out, ok


def square_walls(n, tol=0.07):
    a = 4 * np.arctan2(n[:, 1], n[:, 0])
    z = np.exp(1j * a).mean()
    for _ in range(4):
        near = np.abs(np.angle(np.exp(1j * a) / z)) < 4 * tol
        if near.sum() < 60:
            return None
        z = np.exp(1j * a[near]).mean()
    return float(np.angle(z) / 4) if near.mean() > 0.6 else None


class LidarOdometry:
    def __init__(self, keep=900):
        self.pose = np.zeros(3)
        self.vel = np.zeros(2)
        self.t = None
        self.frames = []
        self.centres = []
        self.keep = keep
        self.quality = 0.0
        self.lost = 0
        self.square = None

    def update(self, t, points, yaw_change=None):
        n, ok = normals(points)
        if self.t is None:
            if ok.sum() < 40:
                return False
            self.t = t
            self.square = square_walls(n[ok])
            self._add(points[ok], n[ok])
            self.quality = 1.0
            return True
        dt = max(1e-3, t - self.t)
        guess = self.pose + np.r_[self.vel * min(dt, 0.4), yaw_change or 0.0]
        if ok.sum() < 40:
            self.lost += 1
            self.quality = 0.0
            return False
        src = points[ok]
        src = src[:: max(1, len(src) // 220)]
        near = [
            self.frames[i]
            for i in np.sort(np.argsort(np.hypot(*(np.array(self.centres) - guess[:2]).T))[:7])
        ]
        ref = np.vstack([f[1] for f in near]).astype(np.float32)
        rn = np.vstack([f[2] for f in near])
        pose = guess.copy()

        s = square_walls(n[ok])
        compass = None
        if s is not None and self.square is not None:
            c = (self.square - s - guess[2] + math.pi / 4) % (math.pi / 2) - math.pi / 4
            if abs(c) < 0.09:
                compass = guess[2] + c
        for i in range(12):
            q = apply(pose, src).astype(np.float32)
            d2 = (q[:, None, 0] - ref[None, :, 0]) ** 2 + (q[:, None, 1] - ref[None, :, 1]) ** 2
            j = d2.argmin(1)
            gate = max(0.12, 0.45 * 0.75**i)
            use = d2[np.arange(len(q)), j] < gate * gate
            if use.sum() < 25:
                break
            m = rn[j[use]]
            e = ((q[use] - ref[j[use]]) * m).sum(1)
            w = 1 / (1 + (e / 0.04) ** 2)
            arm = q[use] - pose[:2]
            J = np.c_[m, m[:, 1] * arm[:, 0] - m[:, 0] * arm[:, 1]]

            prior = np.diag([0.02, 0.02, (6.0 if yaw_change is not None else 0.5)]) * len(e) * 0.1
            H = (J * w[:, None]).T @ J + prior
            g = (J * w[:, None]).T @ e + prior @ np.array(
                [*(pose - guess)[:2], wrap(pose[2] - guess[2])]
            )
            if compass is not None:
                H[2, 2] += len(e) * 4.0
                g[2] += len(e) * 4.0 * wrap(pose[2] - compass)
            step = -np.linalg.solve(H, g)
            pose += step
            pose[2] = wrap(pose[2])
            if i > 3 and np.abs(step).max() < 3e-4:
                break
        q = apply(pose, src).astype(np.float32)
        d2 = (q[:, None, 0] - ref[None, :, 0]) ** 2 + (q[:, None, 1] - ref[None, :, 1]) ** 2
        j = d2.argmin(1)
        good = (np.abs(((q - ref[j]) * rn[j]).sum(1)) < 0.06) & (d2.min(1) < 0.09)
        self.quality = float(good.mean())
        jump = math.dist(pose[:2], guess[:2])
        if self.quality < 0.35 or jump > 0.35:
            self.lost += 1
            self.vel *= 0.5
            self.t = t
            self.pose = guess if self.lost < 4 else self.pose
            return False
        self.vel = 0.45 * self.vel + 0.55 * (pose[:2] - self.pose[:2]) / dt
        self.pose = pose
        self.t = t
        self.lost = 0
        gap = np.hypot(*(np.array(self.centres) - pose[:2]).T).min()
        if gap > 0.45 or (self.quality < 0.70 and gap > 0.15):
            self._add(points[ok], n[ok])
        return True

    def _add(self, p, n):
        s = max(1, len(p) // 260)
        p, n = p[::s], n[::s]
        c, k = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.frames.append(
            (
                self.pose.copy(),
                apply(self.pose, p),
                np.c_[c * n[:, 0] - k * n[:, 1], k * n[:, 0] + c * n[:, 1]],
            )
        )
        self.centres.append(self.pose[:2].copy())
        self.frames = self.frames[-self.keep :]
        self.centres = self.centres[-self.keep :]


class MotionFilter:
    def __init__(self):
        self.p = np.zeros(2)
        self.v = np.zeros(2)
        self.b = np.zeros(2)
        self.hist = []
        self.t = None

    def predict(self, t, acc):
        if self.t is not None and 0 < t - self.t < 0.2:
            dt = t - self.t
            a = np.clip(np.asarray(acc) - self.b, -4, 4)
            self.p = self.p + self.v * dt + 0.5 * a * dt * dt
            self.v = self.v + a * dt
        self.t = t
        self.hist = (self.hist + [(t, self.p.copy())])[-60:]

    def correct(self, t, xy):
        if not self.hist:
            self.p = np.array(xy, float)
            return
        T = [h[0] for h in self.hist]
        old = np.array([np.interp(t, T, [h[1][i] for h in self.hist]) for i in (0, 1)])
        e = np.asarray(xy) - old
        if math.hypot(*e) > 0.5:
            self.p = np.array(xy, float)
            self.v[:] = 0
            self.hist = []
            return
        self.p = self.p + 0.45 * e
        self.v = self.v + 1.3 * e
        self.b = np.clip(self.b - 0.5 * e, -0.6, 0.6)
        self.hist = [(h, q + 0.45 * e) for h, q in self.hist]


class HeightFilter:
    def __init__(self):
        self.z = None
        self.offset = 0.0
        self.t = None
        self.odd = 0

    def update(self, t, rng, roll, pitch, vz=0.0):
        if not (0.05 < rng < 8.0):
            return self.z
        c = math.cos(roll) * math.cos(pitch)
        z = rng * c - TFMINI_Z * c - TFMINI_X * math.sin(pitch) * -1
        if self.z is None:
            self.z = z
            self.t = t
            return z
        dt = min(0.5, t - self.t)
        self.t = t
        guess = self.z + vz * dt
        e = z + self.offset - guess
        if abs(e) > 0.20:
            self.odd += 1
            if self.odd < 4:
                self.z = guess
                return self.z
            self.offset = 0.0 if abs(z - guess) < 0.20 else guess - z
            e = z + self.offset - guess
        self.odd = 0
        self.z = guess + 0.35 * e
        return self.z


class GridMap:
    def __init__(self, res=0.1, low=-16.0, size=320):
        self.res = res
        self.o = (low, low)
        self.n = size
        self.hit = np.zeros((size, size), np.float32)
        self.free = np.zeros((size, size), np.float32)
        self.r = np.arange(0.1, 12, 0.08)
        self.wall = np.zeros((size, size), bool)

    def add(self, pose, pts):
        a = np.arctan2(pts[:, 1], pts[:, 0]) + pose[2]
        d = np.hypot(*pts.T)
        c, s = np.cos(a), np.sin(a)
        m = self.r[None] < d[:, None] - 0.06
        for g, x, y in (
            (self.free, (pose[0] + self.r * c[:, None])[m], (pose[1] + self.r * s[:, None])[m]),
            (self.hit, pose[0] + (d + 0.02) * c, pose[1] + (d + 0.02) * s),
        ):
            ix = ((x - self.o[0]) / self.res).astype(int)
            iy = ((y - self.o[1]) / self.res).astype(int)
            q = (ix >= 0) & (iy >= 0) & (ix < self.n) & (iy < self.n)
            g += np.bincount(iy[q] * self.n + ix[q], minlength=self.n**2).reshape(self.n, self.n)

    def grid(self):

        t = self.hit + self.free
        self.wall = (self.hit >= 2) & (self.hit > np.where(self.wall, 0.07, 0.15) * t)
        g = np.where(t == 0, -1, np.where(self.wall, 100, 0)).astype(np.int16)
        ys, xs = np.nonzero(t)
        k = 5
        y0, x0 = max(0, ys.min() - k), max(0, xs.min() - k)
        return (
            g[y0 : ys.max() + k, x0 : xs.max() + k],
            (self.o[0] + x0 * self.res, self.o[1] + y0 * self.res),
            self.res,
        )
