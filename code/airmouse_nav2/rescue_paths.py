import heapq
import math
import numpy as np
from search_planner import cell, inflate, lookup

CLEARANCE = 0.30
BESIDE = 0.75


def grid_box(x, y, home, size=15):
    c, r = math.floor(x + home[0]), math.floor(y + home[1])
    return f"{chr(65 + c)}{r + 1}" if 0 <= c < size and 0 <= r < size else None


def shortest_order(d):
    n = len(d)
    best = {(1 << (k - 1), k): (d[0][k], None) for k in range(1, n)}
    for mask in range(1, 1 << (n - 1)):
        for k in range(1, n):
            if not mask >> (k - 1) & 1 or (mask, k) in best and mask == 1 << (k - 1):
                continue
            m = mask ^ (1 << (k - 1))
            best[mask, k] = min(
                (best[m, j][0] + d[j][k], j) for j in range(1, n) if m >> (j - 1) & 1
            )
    mask = (1 << (n - 1)) - 1
    k = min(range(1, n), key=lambda k: best[mask, k][0])
    out = []
    while k is not None:
        out.append(k)
        mask, k = mask ^ (1 << (k - 1)), best[mask, k][1]
    return out[::-1]


def _flood(free, start, res):
    h, w = free.shape
    dist = [[math.inf] * w for _ in range(h)]
    prev = {}
    ok = free.tolist()
    dist[start[0]][start[1]] = 0.0
    q = [(0.0, start)]
    steps = [(a, b, math.hypot(a, b) * res) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    while q:
        d, (y, x) = heapq.heappop(q)
        if d > dist[y][x]:
            continue
        for a, b, s in steps:
            v, u = y + a, x + b
            if 0 <= v < h and 0 <= u < w and ok[v][u] and d + s < dist[v][u] - 1e-9:
                dist[v][u] = d + s
                prev[v, u] = (y, x)
                heapq.heappush(q, (d + s, (v, u)))
    return np.asarray(dist), prev


def plan_rescue(grid, origin, res, entry, survivors):
    grid = np.asarray(grid)
    cost = inflate(grid, res, CLEARANCE)
    free = (cost >= 0) & (cost < 99)
    ys, xs = np.nonzero(free)
    X = origin[0] + (xs + 0.5) * res
    Y = origin[1] + (ys + 0.5) * res
    out = {"each": {}, "tour": None, "unreachable": []}
    if not len(xs):
        out["unreachable"] = [s["id"] for s in survivors]
        return out
    point = lambda c: (origin[0] + (c[1] + 0.5) * res, origin[1] + (c[0] + 0.5) * res)

    def clear(a, b, mask):
        t = np.linspace(0, 1, max(2, int(math.dist(a, b) / (res * 0.25))))
        return bool(
            lookup(
                mask, origin, res, a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), False
            ).all()
        )

    sight = (grid >= 0) & (grid < 65)

    def trace(prev, a, b):
        p = [b]
        while p[-1] != a:
            p.append(prev[p[-1]])
        p = [point(c) for c in p[::-1]]
        r = [p[0]]
        i = 0
        while i < len(p) - 1:
            j = next((j for j in range(len(p) - 1, i + 1, -1) if clear(p[i], p[j], free)), i + 1)
            r.append(p[j])
            i = j
        return r

    length = lambda p: sum(math.dist(a, b) for a, b in zip(p, p[1:]))
    i = int(np.argmin(np.hypot(X - entry[0], Y - entry[1])))
    start = (int(ys[i]), int(xs[i]))
    reach, prev = _flood(free, start, res)
    nodes = [start]
    ids = []
    for s in survivors:
        d = np.hypot(X - s["x"], Y - s["y"])
        best = None
        for j in np.argsort(reach[ys, xs] + d * 0.5):
            if d[j] > BESIDE or not math.isfinite(reach[ys[j], xs[j]]):
                continue
            q = (X[j], Y[j])
            k = max(0.0, 1 - 0.4 / max(d[j], 0.01))
            if clear(q, (q[0] + k * (s["x"] - q[0]), q[1] + k * (s["y"] - q[1])), sight):
                best = (int(ys[j]), int(xs[j]))
                break
        if best is None:
            out["unreachable"].append(s["id"])
            continue
        p = trace(prev, start, best)
        out["each"][s["id"]] = {"path": p, "length_m": round(length(p), 2)}
        nodes.append(best)
        ids.append(s["id"])
    if ids:
        floods = [(reach, prev)] + [_flood(free, n, res) for n in nodes[1:]]
        legs = {
            (a, b): trace(floods[a][1], nodes[a], nodes[b])
            for a in range(len(nodes))
            for b in range(1, len(nodes))
            if a != b
        }
        d = [
            [0 if a == b or b == 0 else length(legs[a, b]) for b in range(len(nodes))]
            for a in range(len(nodes))
        ]
        order = shortest_order(d)
        path = [point(start)]
        for a, b in zip([0] + order, order):
            path += legs[a, b][1:]
        out["tour"] = {
            "order": [ids[k - 1] for k in order],
            "path": path,
            "length_m": round(length(path), 2),
        }
    return out
