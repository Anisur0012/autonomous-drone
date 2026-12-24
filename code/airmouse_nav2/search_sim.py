import argparse
import math
import sys
import numpy as np
import xml.etree.ElementTree as E
from search_planner import *


def load(path):
    walls = []
    dolls = []
    start = None
    for m in E.parse(path).iter("model"):
        n = m.get("name")
        p = list(map(float, (m.findtext("pose") or "0 0 0 0 0 0").split()))
        if "survivor_dummy" in n:
            dolls.append(p[:2])
            walls.append((p[0] - 0.2, p[0] + 0.2, p[1] - 0.2, p[1] + 0.2))
            continue
        if n == "airmouse_car":
            start = p[:2]
            continue
        if n in ("floor", "home_pad") or "room_floor" in n:
            continue
        s = list(map(float, m.find(".//box/size").text.split()))
        c, q = abs(math.cos(p[5])), abs(math.sin(p[5]))
        w, h = s[0] * c + s[1] * q, s[0] * q + s[1] * c
        walls.append((p[0] - w / 2, p[0] + w / 2, p[1] - h / 2, p[1] + h / 2))
    sx, sy = start
    return [(a - sx, b - sx, c - sy, d - sy) for a, b, c, d in walls], [
        (x - sx, y - sy) for x, y in dolls
    ]


def simulate(path, seed=0, limit=2400, noise=0.03, verbose=False):
    rng = np.random.default_rng(seed)
    walls, dolls = load(path)
    R = 0.05
    o = (-1.0, -1.0)
    N = int(16.5 / R)
    truth = np.zeros((N, N), np.int16)
    for a, b, c, d in walls:
        truth[
            max(0, int((c - o[1]) / R)) : int((d - o[1]) / R) + 1,
            max(0, int((a - o[0]) / R)) : int((b - o[0]) / R) + 1,
        ] = 100
    res = 0.1
    M = int(16.5 / res)
    grid = np.full((M, M), -1, np.int16)
    hits = np.zeros((M, M), int)
    cov = Coverage()
    leads = Leads()
    found = []
    pose = (0.0, 0.0, 0.0)
    t = 0.0
    metres = 0.0
    blocked = []
    log = []
    rays = np.arange(500) * 2 * math.pi / 500
    rr = np.arange(0.05, 12, 0.045)

    def scan():
        x = pose[0] + rr * np.cos(rays)[:, None]
        y = pose[1] + rr * np.sin(rays)[:, None]
        v = lookup(truth, o, R, x, y, 100) >= 65
        first = np.where(v.any(1), v.argmax(1), len(rr) - 1)
        keep = np.arange(len(rr))[None, :] < first[:, None]
        iy = ((y - o[1]) / res).astype(int).clip(0, M - 1)
        ix = ((x - o[0]) / res).astype(int).clip(0, M - 1)
        f = grid[iy[keep], ix[keep]]
        grid[iy[keep], ix[keep]] = np.where(f == 100, 100, 0)
        h = rr[first] + 0.02 + rng.normal(0, noise * 0.5, len(rr[first]))
        dx, dy = rng.normal(0, noise, 2)
        a = ((pose[1] + dy + h * np.sin(rays) - o[1]) / res).astype(int).clip(0, M - 1)
        b = ((pose[0] + dx + h * np.cos(rays) - o[0]) / res).astype(int).clip(0, M - 1)
        np.add.at(hits, (a, b), 1)
        grid[(hits >= 12)] = 100

    def look():
        cov.mark(grid, o, res, pose)
        for i, (x, y) in enumerate(dolls):
            d = math.dist((x, y), pose[:2])
            a = math.atan2(y - pose[1], x - pose[0])
            if d > 5 or abs(wrap(a - pose[2])) > 0.6:
                continue
            s = np.arange(0, max(0.05, d - 0.35), 0.04)
            if (
                lookup(truth, o, R, pose[0] + s * math.cos(a), pose[1] + s * math.sin(a), 100) >= 65
            ).any():
                continue
            if any(q["i"] == i for q in found):
                continue
            if d < 2.1:
                found.append({"i": i, "x": x, "y": y})
                log.append((round(t), "found", i + 1))
                continue
            leads.add(
                [
                    dict(
                        x=x + rng.normal(0, 0.12 * d / 2),
                        y=y + rng.normal(0, 0.12 * d / 2),
                        confidence=0.94,
                        fused=True,
                    )
                ]
                * 2,
                t,
                pose[:2],
            )

    def drive(goal, cost, early):
        nonlocal pose, t, metres
        dist = reachable(cost, o, res, goal)
        iy, ix = cell(pose, o, res)
        prev = None
        n0 = len(found)
        steps = 0
        target = goal[:2]
        k = 6
        sub = dist[max(0, iy - k) : iy + k + 1, max(0, ix - k) : ix + k + 1]
        if not np.isfinite(sub).any():
            return False
        y, x = iy, ix
        if not np.isfinite(dist[y, x]):
            j = np.unravel_index(np.argmin(sub), sub.shape)
            y, x = max(0, iy - k) + j[0], max(0, ix - k) + j[1]
        while dist[y, x] > 0.01:
            nb = [
                (dist[y + a, x + b] + 0.1 * math.hypot(a, b), y + a, x + b)
                for a in (-1, 0, 1)
                for b in (-1, 0, 1)
                if (a or b)
            ]
            _, y, x = min(nb)
            p = (o[0] + (x + 0.5) * res, o[1] + (y + 0.5) * res)
            d = math.dist(p, pose[:2])
            h = math.atan2(p[1] - pose[1], p[0] - pose[0])
            t += d / SPEED + max(0, abs(wrap(h - pose[2])) - 0.8) / TURN
            metres += d
            pose = (*p, h)
            steps += 1
            if steps % 2 == 0:
                scan()
                look()
            if len(found) > n0:
                return True
            if early and leads.best(t, pose[:2], found):
                return True
            if steps % 8 == 0 and early and early():
                return True
        turn(goal[2])
        return True

    def turn(h):
        nonlocal pose, t
        while abs(wrap(h - pose[2])) > 0.05:
            s = max(-0.15, min(0.15, wrap(h - pose[2])))
            pose = (pose[0], pose[1], wrap(pose[2] + s))
            t += 0.15 / TURN
            if len(found) < len(dolls):
                look()
        scan()

    scan()
    look()
    passes = 0
    while t < limit and len(found) < len(dolls):
        cost = inflate(grid, res, 0.38)
        l = leads.best(t, pose[:2], found)
        if l:
            v = approach_view(
                grid, o, res, cost, o, res, pose[:2], l["at"], l.setdefault("views", [])
            )
            if v is None:
                leads.failed(l, t, False)
                continue
            n = len(found)
            l["views"].append(v)
            drive(v, cost, None)
            t += 2
            if len(found) == n:
                leads.failed(l, t, True)
            continue
        v = next_view(grid, o, res, cost, o, res, pose, cov, blocked)
        if v is None:
            passes += 1
            log.append((round(t), "pass done"))
            if passes >= 3:
                break
            cov.reset()
            blocked = []
            continue

        def stale():
            g, h = view_gain(grid, o, res, cov, [v[0]], [v[1]])
            return g.max() < 0.3 * v[3]

        at = pose
        if not drive(v, cost, stale) or (
            math.dist(at[:2], pose[:2]) < 0.05 and abs(wrap(at[2] - pose[2])) < 0.06
        ):
            blocked.append(v[:2])
        else:
            t += 1.0
    n = len(found)
    t_found = t
    cost = inflate(grid, res, 0.38)
    ok = drive((0.0, 0.0, 0.0), cost, None)
    if verbose:
        print(log)
    return n, round(t_found), round(t), round(metres, 1), ok, passes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arenas", nargs="+")
    a = p.parse_args()
    for f in a.arenas:
        r = simulate(f, verbose=len(a.arenas) == 1)
        print(
            f"{f}: {r[0]}/6 found at {r[1]}s, home={r[4]} total {r[2] // 60}:{r[2] % 60:02} ({r[3]} m, extra passes {r[5]})",
            flush=True,
        )
