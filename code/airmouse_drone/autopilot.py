import math
import numpy as np
from drone_config import *
from flight_core import *
from search_planner import lookup, Coverage, Leads, next_view, view_gain, approach_view

OBS, OBS_D, LEAD, HOLD = 4.0, 6.0, 1.2, 1.3


class Autopilot:
    def __init__(self):
        self.state = "ground"
        self.mode = "waiting"
        self.detail = "Waiting for sensors"
        self.t0 = None
        self.finished = None
        self.ok_since = None
        self.bad_since = None
        self.coverage = Coverage()
        self.leads = Leads()
        self.lead = None
        self.follow = None
        self.goal = None
        self.kind = ""
        self.blocked = []
        self.home = None
        self.passes = 0
        self.count0 = 0
        self.plan_at = -9
        self.check_at = 0.0
        self.hold_until = 0.0
        self.why = ""
        self.path = []
        self.v = np.zeros(2)
        self.trim = np.zeros(2)
        self.model = None
        self.sent = []
        self.a = np.zeros(2)
        self.w = 0.0
        self.t = None
        self.progress = (0.0, None)
        self.nudges = 0
        self.land_xy = None
        self.hold_xy = None
        self.log = []
        self.return_only = False
        self.cost = None
        self.cost_key = None
        self.radius = RADIUS + 0.05
        self.low = 0.0
        self.slow = 1.0

    def say(self, text):
        if text != self.detail:
            self.detail = text
            self.log.append((self.t, text))

    def elapsed(self):
        return (
            0.0
            if self.t0 is None
            else (self.finished if self.finished is not None else self.t) - self.t0
        )

    def costs(self, m, radius):
        key = (id(m[0]), radius)
        if self.cost_key != key:
            self.cost = costmap(m[0], m[2], radius)
            self.cost_key = key
        return self.cost

    def route(self, s, goal, kind):
        g, o, r = s["map"]
        for radius in (RADIUS + 0.05, RADIUS + 0.01, RADIUS - 0.04):
            p = plan(self.costs(s["map"], radius), o, r, s["pose"][:2], goal)
            if p:
                self.follow = Follower(p, goal[2])
                self.goal = goal
                self.kind = kind
                self.path = p
                self.plan_at = s["t"]
                return True
        return False

    def clear_ahead(self, s):
        f = self.follow
        d = np.arange(f.at, f.s[-1], 0.08)
        if not len(d):
            return True
        c = lookup(
            self.costs(s["map"], RADIUS - 0.02),
            s["map"][1],
            s["map"][2],
            np.interp(d, f.s, f.p[:, 0]),
            np.interp(d, f.s, f.p[:, 1]),
            100,
        )
        return bool(((c >= 0) & (c < 99)).all())

    def begin(self, s, goal, kind):
        if not self.route(s, goal, kind):
            return False
        self.state = "fly"
        self.progress = (s["t"], s["pose"])
        self.check_at = s["t"]
        return True

    def land(self, s, why, xy=None):
        if self.state in ("land", "done"):
            return
        self.state = "land"
        self.why = why
        self.land_xy = np.array(xy if xy is not None else s["pose"][:2])
        self.follow = None
        self.path = []
        self.say(why)

    def step(self, s):
        t = s["t"]
        dt = min(0.2, max(0.01, t - (self.t if self.t is not None else t - 0.05)))
        self.t = t
        if self.state == "done":
            return 0.0, 0.0, 0.0, 0.0, False
        if self.state == "ground":
            if s.get("abort") or not s["healthy"] or s["map"] is None:
                self.ok_since = None
                return 0.0, 0.0, 0.0, 0.0, False
            if self.ok_since is None:
                self.ok_since = t
            if t - self.ok_since < 2.0:
                return 0.0, 0.0, 0.0, 0.0, False
            self.home = tuple(s["pose"])
            self.t0 = t
            self.state = "takeoff"
            self.mode = "search"
            self.say("Taking off")
        self.failsafe(s)
        if not s["healthy"] and self.state != "land":
            if self.bad_since is None:
                self.bad_since = t
                self.say("Position lost: holding still")
            if t - self.bad_since > 4.0:
                self.mode = "incomplete"
                self.land(s, "Landing: position lost")
            self.v[:] = 0
            return 0.0, 0.0, self.climb(s, CRUISE_Z), 0.0, True
        if s["healthy"] and self.bad_since is not None:
            self.bad_since = None
            self.say("Position recovered")
        v = np.zeros(2)
        w = 0.0
        vz = self.climb(s, CRUISE_Z)
        if self.state == "takeoff":
            v = 1.0 * (np.array(self.home[:2]) - s["pose"][:2])
            w = 1.5 * wrap(self.home[2] - s["pose"][2])
            if s["z"] > CRUISE_Z - 0.06:
                self.state = "choose"
        if self.state == "choose":
            self.choose(s)
        if self.state == "fly":
            v, w = self.fly(s)
        elif self.state == "look":
            if self.hold_xy is None:
                self.hold_xy = np.array(s["pose"][:2])
            v = HOLD * (self.hold_xy - s["pose"][:2])
            if s["count"] > self.count0 or t > self.hold_until:
                if s["count"] <= self.count0:
                    self.leads.failed(self.lead, t, True)
                self.state = "choose"
                self.hold_xy = None
        elif self.state == "land":
            e = self.land_xy - s["pose"][:2]
            v = np.clip(1.0 * e, -0.25, 0.25)
            if not s["healthy"]:
                v[:] = 0
            settled = math.hypot(*e) < 0.08 and math.hypot(*s["vel"]) < 0.12
            if settled or self.why != "Landing at home" or s["z"] < CRUISE_Z - 0.15:
                vz = -DESCEND if s["z"] > REST_Z + 0.12 else -0.12
            if s["z"] < REST_Z + 0.03:
                self.low += dt
                if self.low > 0.4:
                    self.finished = t
                    self.state = "done"
                    home = math.dist(s["pose"][:2], self.home[:2]) < 0.35
                    if self.mode != "aborted":
                        self.mode = "complete" if home and s["count"] >= TARGET else "incomplete"
                    self.say(
                        "All survivors found; landed at home"
                        if self.mode == "complete"
                        else (
                            f"Landed at home; {TARGET - s['count']} survivors not found"
                            if home and s["count"] < TARGET
                            else self.why.replace("Landing", "Landed")
                        )
                    )
                    return 0.0, 0.0, 0.0, 0.0, False
        return self.command(s, v, w, vz, dt)

    def climb(self, s, z):
        return float(np.clip(1.4 * (z - s["z"]), -DESCEND, CLIMB))

    def failsafe(self, s):
        if self.state == "land":
            return
        if s.get("abort"):
            self.mode = "aborted"
            self.land(s, "Landing: operator abort")
        elif s["battery"] < BATTERY_LAND:
            self.mode = "incomplete"
            self.land(s, "Landing: battery critical")
        elif not self.return_only:
            why = (
                "battery low"
                if s["battery"] < BATTERY_RETURN
                else "ground station link lost"
                if not s["link"]
                else "time limit"
                if self.elapsed() > RETURN_AT
                else None
            )
            if why:
                self.return_only = True
                self.say("Returning home: " + why)
                if self.state in ("fly", "look"):
                    self.state = "choose"

    def command(self, s, v, w, vz, dt):
        a = (np.asarray(v, float) - self.v) / 0.25
        n = math.hypot(*a)
        a = a * min(1.0, A_MAX / n) if n else a
        j = a - self.a
        n = math.hypot(*j)
        self.a = self.a + j * min(1.0, JERK * dt / n) if n else self.a
        self.v = self.v + self.a * dt
        self.w += float(
            np.clip(np.clip(w, -YAW_RATE, YAW_RATE) - self.w, -YAW_ACC * dt, YAW_ACC * dt)
        )

        flying = s["z"] > REST_Z + 0.10

        if flying:
            if self.model is None:
                self.model = np.array(s["vel"], float)
            old = self.sent[0] if self.sent else np.zeros(2)
            e = s["vel"] - self.model
            self.model = self.model + dt * ((old - self.trim - self.model) / LAG + OBS * e)
            self.trim = np.clip(self.trim - dt * OBS_D * e, -0.3, 0.3)
        c, q = math.cos(s["pose"][2]), math.sin(s["pose"][2])
        R = np.array([[c, q], [-q, c]])
        safe = shield(R @ self.v, s["points"], moving=R @ s["vel"]) if flying else R @ self.v
        self.v = R.T @ safe
        out = safe + R @ self.trim + (LEAD * (safe - R @ s["vel"]) if flying else 0.0)
        self.sent = (self.sent + [R.T @ out])[-max(1, round(CMD_DELAY / dt)) :]
        return float(out[0]), float(out[1]), float(vz), self.w, True

    def choose(self, s):
        t = s["t"]
        self.lead = None
        self.follow = None
        if self.return_only or s["count"] >= TARGET or self.passes >= 3:
            self.mode = "return"
            if not self.return_only:
                self.say("Returning home")
            if not self.begin(s, self.home, "home"):
                self.radius_retry(s)
            return
        g, o, r = s["map"]
        cost = self.costs(s["map"], RADIUS + 0.05)
        lead = self.leads.best(t, s["pose"][:2], s["report"])
        if lead is not None:
            v = approach_view(
                g, o, r, cost, o, r, s["pose"][:2], lead["at"], lead.setdefault("views", [])
            )
            if v is None or not self.begin(s, v, "lead"):
                self.leads.failed(lead, t, False)
                return
            self.lead = lead
            self.count0 = s["count"]
            lead["views"].append(v)
            self.say(f"Checking possible survivor near ({lead['at'][0]:.1f}, {lead['at'][1]:.1f})")
            return
        self.blocked = [b for b in self.blocked if b[2] > t]
        v = next_view(
            g,
            o,
            r,
            cost,
            o,
            r,
            s["pose"],
            self.coverage,
            self.blocked,
            3.2 if self.passes == 0 else 2.2,
        )
        if v is None:
            if self.blocked:
                self.blocked = []
                self.passes += 0.25
                return
            self.passes = math.floor(self.passes) + 1
            self.coverage.reset()
            self.say(f"Search pass {self.passes} finished; {TARGET - s['count']} missing")
            return
        if self.begin(s, v[:3], "view"):
            self.gain = v[3]
            self.say(f"Searching near ({v[0]:.1f}, {v[1]:.1f})")
        else:
            self.blocked.append((*v[:2], t + 60.0))

    def radius_retry(self, s):
        self.nudge(s)

    def nudge(self, s):
        self.nudges += 1
        p = s["points"]
        best = None
        for a in np.arange(16) * math.pi / 8:
            u = np.array([math.cos(a), math.sin(a)])
            along = p @ u
            side = np.abs(p @ np.array([-u[1], u[0]]))
            hit = along[(along > 0) & (side < RADIUS + 0.05)]
            free = min(1.5, (hit.min() if len(hit) else 9.0) - RADIUS)
            if best is None or free > best[0]:
                best = (free, a)
        a = s["pose"][2] + best[1]
        d = min(0.4, max(0.0, best[0] - MARGIN))
        q = (s["pose"][0] + d * math.cos(a), s["pose"][1] + d * math.sin(a))
        self.follow = Follower([s["pose"][:2], q], s["pose"][2])
        self.goal = (*q, s["pose"][2])
        self.kind = "nudge"
        self.state = "fly"
        self.path = []
        self.progress = (s["t"], s["pose"])
        self.say("Moving to open space")

    def fly(self, s):
        t = s["t"]
        p = s["pose"]
        v, w, arrived = self.follow.step(p, V_MAX, s["vel"])
        if arrived:
            if self.kind == "home":
                self.land(s, "Landing at home", self.home[:2])
                return np.zeros(2), 0.0
            if self.kind == "lead":
                self.state = "look"
                self.hold_until = t + 4.0
                self.hold_xy = None
                self.say("Confirming survivor")
                return np.zeros(2), 0.0
            if self.kind == "view":
                gain, _ = view_gain(*s["map"], self.coverage, [self.goal[0]], [self.goal[1]])
                if gain.max() > 0.8 * self.gain:
                    self.blocked.append((*self.goal[:2], t + 60.0))
            self.state = "choose"
            return v * 0, 0.0
        t1, p1 = self.progress
        if p1 is None or math.dist(p1[:2], p[:2]) > 0.15 or abs(wrap(p1[2] - p[2])) > 0.25:
            self.progress = (t, p)
        elif t - t1 > 5.0:
            if self.kind == "view":
                self.blocked.append((*self.goal[:2], t + 60.0))
            elif self.kind == "lead" and self.lead:
                self.leads.failed(self.lead, t, False)
            if self.kind == "nudge":
                self.state = "choose"
            else:
                self.nudge(s)
            return np.zeros(2), 0.0
        if self.kind == "nudge" and self.follow.remaining < 0.1:
            self.state = "choose"
            return v * 0, 0.0
        if self.kind == "lead" and s["count"] > self.count0:
            self.state = "choose"
            return v, w
        if self.kind in ("view", "lead") and s["count"] >= TARGET:
            self.state = "choose"
            return v, w
        if t - self.check_at > 1.2 and self.kind != "nudge":
            self.check_at = t
            if self.kind == "view":
                gain, _ = view_gain(*s["map"], self.coverage, [self.goal[0]], [self.goal[1]])
                if self.leads.best(t, p[:2], s["report"]) is not None or gain.max() < max(
                    0.25, 0.3 * self.gain
                ):
                    self.state = "choose"
                    return v, w

            if (
                self.follow.remaining > 0.5
                and not self.clear_ahead(s)
                and not self.route(s, self.goal, self.kind)
            ):
                if self.kind == "view":
                    self.blocked.append((*self.goal[:2], t + 60.0))
                self.state = "choose"
        return v, w
