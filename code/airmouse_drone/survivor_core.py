import math
import numpy as np
from drone_config import *


def plausible_survivor_box(bbox, width, height):
    x1, y1, x2, y2 = map(float, bbox)
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 15 or not all(map(math.isfinite, (x1, y1, x2, y2))):
        return False
    if y1 <= 3 and y2 >= height - 3:
        return False

    if (
        y1 <= 4
        and y2 <= GUARD_VIEW[1] * height
        and (x2 <= GUARD_VIEW[0] * width or x1 >= (1 - GUARD_VIEW[0]) * width)
    ):
        return False
    if x1 <= 3 and x2 >= width - 3:
        return False
    return 0.12 <= w / h <= 0.95


def project_lidar(
    bbox, width, height, ranges, angle_min, angle_step, range_min, range_max, strict=False
):
    x1, y1, x2, y2 = map(float, bbox)
    if x2 - x1 < 8 or y2 - y1 < 15:
        return None
    clipped = y1 < 3 or y2 > height - 3
    if clipped and not strict:
        return None
    f = width / (2 * math.tan(CAMERA_HFOV / 2))

    prior = f * 1.005 / (y2 - y1)
    if not 0.35 < prior < 7.0:
        return None
    r = np.asarray(ranges, dtype=float)
    a = angle_min + np.arange(len(r)) * angle_step
    ok = np.isfinite(r) & (r >= range_min) & (r < min(range_max, 8.0))
    r = r[ok]
    a = a[ok]
    if not len(r):
        return None
    x = r * np.cos(a)
    y = r * np.sin(a)
    dx = x - CAMERA_X
    dz = LIDAR_Z - CAMERA_Z
    c, s = 1.0, 0.0
    depth = c * dx + s * dz
    vert = -s * dx + c * dz
    with np.errstate(divide="ignore", invalid="ignore"):
        u = width / 2 - f * y / depth
        v = height / 2 - f * vert / depth
    tolerance = max(0.28, 0.30 * prior) if strict else max(0.35, 0.30 * prior)
    margin = max(3.0, 0.12 * (x2 - x1)) if strict else max(3.0, 0.1 * (x2 - x1))
    hits = (
        (depth > 0.15)
        & (u >= x1 - margin)
        & (u <= x2 + margin)
        & (v >= y1 - 8)
        & (v <= y2 + 8)
        & ((np.abs(depth - prior) < tolerance) | (strict & clipped & (depth < 2.05)))
    )
    if np.count_nonzero(hits) < 2:
        return None
    index = np.flatnonzero(hits)
    depths = depth[index]

    best = None
    for d in depths:
        group = index[np.abs(depths - d) < 0.22]
        if len(group) < 2:
            continue
        med = float(np.median(depth[group]))
        score = abs(med - prior) + 0.10 / len(group)
        if best is None or score < best[0]:
            best = (score, group)
    if best is None:
        return None
    idx = best[1]
    px = float(np.median(x[idx]))
    py = float(np.median(y[idx]))

    rho = math.hypot(px, py)
    if rho < 0.2:
        return None
    if strict:
        if not 0.65 <= rho <= 2.20 or (prior > 2.65 and not clipped):
            return None
        if abs(float(np.median(u[idx])) - (x1 + x2) / 2) > 0.40 * (x2 - x1) + 3:
            return None

        if float(np.ptp(y[idx])) > 0.70:
            return None

        center_angle = math.atan2(py, px)
        delta = (a - center_angle + math.pi) % (2 * math.pi) - math.pi
        flank = (np.abs(delta) > 0.36 / rho) & (np.abs(delta) < 0.66 / rho)
        if np.count_nonzero(flank) >= 3 and np.median(r[flank]) < rho + 0.17:
            return None

    seen = float(
        np.ptp(-math.sin(math.atan2(py, px)) * x[idx] + math.cos(math.atan2(py, px)) * y[idx])
    )
    ahead = float(np.interp(seen, [0.24, 0.45], [0.28, 0.10])) if strict else 0.10
    return (px * (1 + ahead / rho), py * (1 + ahead / rho))


def world_point(local, pose):
    x, y, h = pose
    u, v = local
    return x + math.cos(h) * u - math.sin(h) * v, y + math.sin(h) * u + math.cos(h) * v


class SurvivorTracks:
    def __init__(self, confirmations=3, merge_radius=1.0, strict=False):
        self.tracks = []
        self.confirmations = confirmations
        self.merge_radius = merge_radius
        self.strict = strict

    def add(self, point, stamp, confidence):

        self.tracks = [t for t in self.tracks if t["id"] is not None or stamp - t["last"] < 25.0]
        match = [t for t in self.tracks if math.dist(t["position"], point) < self.merge_radius]
        t = min(match, key=lambda t: math.dist(t["position"], point)) if match else None
        if t is None:
            t = {
                "position": tuple(point),
                "samples": [],
                "last": -1.0,
                "id": None,
                "confidence": 0.0,
            }
            self.tracks.append(t)
        if stamp <= t["last"] + 1e-6:
            return None
        if self.strict and t["id"] is not None:
            t["last"] = stamp
            return None
        if self.strict and stamp - t["last"] > 2.5:
            t["samples"] = []
        t["last"] = stamp
        t["samples"].append((point, confidence, stamp))
        t["samples"] = t["samples"][-12:]
        t["position"] = tuple(np.median([p for p, _, _ in t["samples"]], axis=0))
        t["confidence"] = float(np.mean([c for _, c, _ in t["samples"]]))
        stable = not self.strict or (
            t["samples"][-1][2] - t["samples"][0][2] >= 0.65
            and t["samples"][-1][2] - t["samples"][0][2] <= 3.0
            and max(math.dist(p, t["position"]) for p, _, _ in t["samples"]) <= 0.30
        )

        span = t["samples"][-1][2] - t["samples"][0][2]
        if self.strict and not stable and span >= 0.65 and len(t["samples"]) >= self.confirmations:
            t["samples"] = t["samples"][-self.confirmations + 1 :]
        if (
            t["id"] is None
            and len(t["samples"]) >= self.confirmations
            and t["confidence"] >= (0.65 if self.strict else 0.55)
            and stable
        ):
            t["id"] = max([q["id"] or 0 for q in self.tracks]) + 1
            t["confirmed_at"] = stamp
            t["peak_confidence"] = max(c for _, c, _ in t["samples"])
            return t["id"]
        return None

    def confirmed(self):
        return sorted([t for t in self.tracks if t["id"] is not None], key=lambda t: t["id"])


class MapLandmarkTracks(SurvivorTracks):
    def __init__(self, confirmations=4, merge_radius=1.10):
        super().__init__(confirmations, merge_radius, strict=True)

    def known(self, point, odom_point=None):
        candidates = []
        for t in self.confirmed():
            d = math.dist(t["position"], point)
            if d < self.merge_radius:
                candidates.append((d, t))
            elif (
                odom_point is not None
                and "odom_anchor" in t
                and d < 1.60
                and math.dist(t["odom_anchor"], odom_point) < 0.55
            ):
                candidates.append((d, t))
        return min(candidates, key=lambda x: x[0])[1] if candidates else None

    def observe(self, local, raw_pose, correction, stamp, confidence):
        raw = world_point(local, raw_pose)
        point = world_point(raw, correction)
        if self.known(point, raw) is not None:
            return None
        number = self.add(point, stamp, confidence)
        if number is not None:
            t = next(t for t in self.confirmed() if t["id"] == number)
            t["odom_anchor"] = raw
        return number
