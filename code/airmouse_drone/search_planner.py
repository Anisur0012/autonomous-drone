import heapq
import math
import os
import numpy as np

FOV = float(os.environ.get("AIRMOUSE_CAMERA_FOV") or 1.15)
VIEW_RANGE = 3.2
SPEED, TURN = 0.45, 0.90
DETOUR = 2.5
GAIN_CAP = 9.0
UNKNOWN_DEPTH = 1.0


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def cell(p, origin, res):
    return int(math.floor((p[1] - origin[1]) / res)), int(math.floor((p[0] - origin[0]) / res))


def lookup(grid, origin, res, x, y, outside=-1):
    ix = np.floor((np.asarray(x) - origin[0]) / res).astype(int)
    iy = np.floor((np.asarray(y) - origin[1]) / res).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < grid.shape[1]) & (iy < grid.shape[0])
    return np.where(
        ok, grid[np.clip(iy, 0, grid.shape[0] - 1), np.clip(ix, 0, grid.shape[1] - 1)], outside
    )


def inflate(grid, res, radius, extent=0.85, scale=4.0):
    dist = np.full(grid.shape, np.inf)
    ys, xs = np.nonzero(grid >= 65)
    k = int(extent / res) + 1
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            d = math.hypot(dx, dy) * res
            if d > extent:
                continue
            a, b = ys + dy, xs + dx
            m = (a >= 0) & (b >= 0) & (a < grid.shape[0]) & (b < grid.shape[1])
            np.minimum.at(dist, (a[m], b[m]), d)
    cost = np.zeros(grid.shape, np.int16)
    soft = dist <= extent
    cost[soft] = (98 * np.exp(-scale * (dist[soft] - radius))).clip(0, 98)
    cost[dist <= radius] = 99
    cost[dist == 0] = 100
    cost[(grid < 0) & (dist > radius)] = -1
    return cost


def reachable(cost, origin, res, robot):
    h, w = cost.shape
    dist = np.full((h, w), np.inf)
    iy, ix = cell(robot, origin, res)
    free = (cost >= 0) & (cost < 99)
    k = int(0.5 / res)
    start = [
        (math.hypot(y - iy, x - ix), y, x)
        for y in range(max(0, iy - k), min(h, iy + k + 1))
        for x in range(max(0, ix - k), min(w, ix + k + 1))
        if free[y, x]
    ]
    if not start:
        return dist
    _, y, x = min(start)
    dist[y, x] = 0.0
    queue = [(0.0, y, x)]
    ok = free.tolist()
    weight = (res * (1 + cost.clip(0) * 0.015)).tolist()
    best = dist.tolist()
    diag = math.sqrt(2)
    while queue:
        d, y, x = heapq.heappop(queue)
        if d > best[y][x]:
            continue
        for dy, dx, s in (
            (0, 1, 1),
            (0, -1, 1),
            (1, 0, 1),
            (-1, 0, 1),
            (1, 1, diag),
            (1, -1, diag),
            (-1, 1, diag),
            (-1, -1, diag),
        ):
            v, u = y + dy, x + dx
            if 0 <= v < h and 0 <= u < w and ok[v][u]:
                n = d + s * weight[v][u]
                if n < best[v][u] - 1e-9:
                    best[v][u] = n
                    heapq.heappush(queue, (n, v, u))
    return np.asarray(best)


def _rays(grid, origin, res, xs, ys, angles, length):
    r = np.arange(0.25, length + 1e-6, res * 0.8)
    px = xs[:, None, None] + r * np.cos(angles)[None, :, None]
    py = ys[:, None, None] + r * np.sin(angles)[None, :, None]
    v = lookup(grid, origin, res, px, py)
    open_ = np.cumprod(v < 65, axis=2).astype(bool)
    unknown = np.cumsum((v < 0) & open_, axis=2) * res * 0.8
    return px, py, r, open_ & (unknown <= UNKNOWN_DEPTH) & ~((unknown > 0) & (v >= 0)), v


class Coverage:
    def __init__(self, res=0.1, half=40.0):
        self.res = res
        self.origin = (-half, -half)
        n = int(2 * half / res)
        self.seen = np.zeros((n, n), np.int8)

    def mark(self, grid, origin, res, pose, view=VIEW_RANGE, fov=FOV):
        a = pose[2] + np.arange(-fov / 2, fov / 2 + 0.01, 0.02)
        px, py, _, vis, _ = _rays(
            grid, origin, res, np.array([pose[0]]), np.array([pose[1]]), a, view
        )
        ix = np.floor((px[vis] - self.origin[0]) / self.res).astype(int)
        iy = np.floor((py[vis] - self.origin[1]) / self.res).astype(int)
        ok = (ix >= 0) & (iy >= 0) & (ix < self.seen.shape[1]) & (iy < self.seen.shape[0])
        self.seen[iy[ok], ix[ok]] = 1

    def seen_at(self, x, y):
        return bool(lookup(self.seen, self.origin, self.res, x, y, 0))

    def unseen(self, grid, origin, res):
        y, x = np.mgrid[: grid.shape[0], : grid.shape[1]]
        s = lookup(
            self.seen,
            self.origin,
            self.res,
            origin[0] + (x + 0.5) * res,
            origin[1] + (y + 0.5) * res,
            0,
        )
        return (grid >= 0) & (grid < 65) & (s == 0)

    def reset(self):
        self.seen[:] = 0


def view_gain(grid, origin, res, coverage, xs, ys, view=VIEW_RANGE, fov=FOV):
    n = 48
    angles = np.arange(n) * 2 * math.pi / n
    px, py, r, vis, _ = _rays(
        grid, origin, res, np.asarray(xs, float), np.asarray(ys, float), angles, view
    )
    new = vis & (lookup(coverage.seen, coverage.origin, coverage.res, px, py, 1) == 0)
    per = (new * r).sum(2) * res * 0.8 * (2 * math.pi / n)
    k = max(1, int(round(fov / (2 * math.pi / n))))
    total = sum(np.roll(per, -i, axis=1) for i in range(k))
    return total, (angles + (k - 1) * math.pi / n)


def next_view(
    grid,
    origin,
    res,
    cost,
    corigin,
    cres,
    pose,
    coverage,
    blocked=(),
    view=VIEW_RANGE,
    min_gain=0.30,
):
    dist = reachable(cost, corigin, cres, pose[:2])
    stride = max(1, round(0.4 / cres))

    pts = []
    h, w = cost.shape
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            block = dist[y : y + stride, x : x + stride]
            m = np.isfinite(block)
            if m.any():
                c = np.where(m, cost[y : y + stride, x : x + stride], 999)
                j = np.unravel_index(np.argmin(c), c.shape)
                pts.append(
                    (
                        corigin[0] + (x + j[1] + 0.5) * cres,
                        corigin[1] + (y + j[0] + 0.5) * cres,
                        float(block[j]),
                        float(c[j]),
                    )
                )
    if not pts:
        return None
    pts.append((pose[0], pose[1], 0.0, 50.0))
    p = np.array(pts)
    p = p[[all(math.dist(q[:2], b[:2]) >= 0.6 for b in blocked) for q in p]]
    if not len(p):
        return None
    total, heads = view_gain(grid, origin, res, coverage, p[:, 0], p[:, 1], view)
    travel = np.arctan2(p[:, 1] - pose[1], p[:, 0] - pose[0])
    here = p[:, 2] < 0.15
    arrive = np.where(here, pose[2], travel)[:, None]
    turn = np.abs((heads[None, :] - arrive + math.pi) % (2 * math.pi) - math.pi)
    seconds = 3.0 + p[:, 2:3] / SPEED * DETOUR + turn / TURN + p[:, 3:4] * 0.08
    score = np.where(total >= min_gain, np.minimum(total, GAIN_CAP) / seconds, -1)
    i, j = np.unravel_index(np.argmax(score), score.shape)
    if score[i, j] <= 0:
        return None
    return float(p[i, 0]), float(p[i, 1]), wrap(float(heads[j])), float(total[i, j])


def approach_view(grid, origin, res, cost, corigin, cres, robot, target, blocked=()):
    dist = reachable(cost, corigin, cres, robot)
    best = None
    for d in (1.25, 1.05, 1.5, 1.75):
        for a in np.arange(24) * math.pi / 12:
            x = target[0] + d * math.cos(a)
            y = target[1] + d * math.sin(a)
            iy, ix = cell((x, y), corigin, cres)
            if not (0 <= iy < dist.shape[0] and 0 <= ix < dist.shape[1]) or not np.isfinite(
                dist[iy, ix]
            ):
                continue
            if any(math.dist((x, y), b[:2]) < 0.6 for b in blocked):
                continue
            t = np.arange(0.0, max(0.1, d - 0.42), res * 0.5) / d
            v = lookup(grid, origin, res, x + t * (target[0] - x), y + t * (target[1] - y))
            if (v >= 65).any() or (v < 0).any():
                continue
            q = dist[iy, ix] + 0.012 * cost[iy, ix] + 4 * abs(d - 1.25)
            if best is None or q < best[0]:
                best = (q, x, y, math.atan2(target[1] - y, target[0] - x))
    return best[1:] if best else None


class Leads:
    def __init__(self, radius=1.2, attempts=4):
        self.items = []
        self.radius = radius
        self.attempts = attempts

    def add(self, observations, now, robot):
        for o in observations:
            p = (float(o["x"]), float(o["y"]))
            if o.get("id") is not None or not all(map(math.isfinite, p)):
                continue

            if o["confidence"] < (0.75 if o["fused"] else 0.86):
                continue
            if math.dist(p, robot) > 6.0:
                continue
            near = [l for l in self.items if math.dist(l["at"], p) < self.radius]
            if near:
                l = min(near, key=lambda l: math.dist(l["at"], p))
            else:
                l = {"at": p, "hits": [], "tries": 0, "after": 0.0}
                self.items.append(l)
            l["hits"] = (l["hits"] + [(math.dist(p, robot), p)])[-10:]
            close = sorted(l["hits"])[:5]
            l["at"] = tuple(float(v) for v in np.median([q for _, q in close], axis=0))

    def best(self, now, robot, confirmed):
        self.items = [
            l
            for l in self.items
            if all(math.dist(l["at"], (s["x"], s["y"])) >= 1.3 for s in confirmed)
        ]
        ready = [
            l
            for l in self.items
            if len(l["hits"]) >= 3 and l["after"] <= now and l["tries"] < self.attempts
        ]
        return min(ready, key=lambda l: (l["tries"], math.dist(l["at"], robot))) if ready else None

    def failed(self, lead, now, reached):
        lead["tries"] += 2 if reached else 1
        lead["after"] = now + 45.0
        lead["hits"] = lead["hits"][-3:]
