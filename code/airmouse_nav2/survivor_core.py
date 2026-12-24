import math
import numpy as np


def project_lidar(
    bbox, width, height, ranges, angle_min, angle_step, range_min, range_max, strict=False
):
    x1, y1, x2, y2 = map(float, bbox)
    if x2 - x1 < 8 or y2 - y1 < 15:
        return None
    clipped = y1 < 3 or y2 > height - 3
    if clipped and not strict:
        return None
    f = width / (2 * math.tan(0.7))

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
    dx = x - 0.11
    dz = 0.212 - 0.35
    c, s = math.cos(0.13), math.sin(0.13)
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

        if float(np.ptp(y[idx])) > 0.52:
            return None

        center_angle = math.atan2(py, px)
        delta = (a - center_angle + math.pi) % (2 * math.pi) - math.pi
        flank = (np.abs(delta) > 0.36 / rho) & (np.abs(delta) < 0.66 / rho)
        if np.count_nonzero(flank) >= 3 and np.median(r[flank]) < rho + 0.17:
            return None
    return (px * (1 + 0.10 / rho), py * (1 + 0.10 / rho))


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
        if self.strict and not stable and len(t["samples"]) >= self.confirmations:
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
