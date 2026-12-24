import math
import unittest
import numpy as np
import flight_sim as F
from drone_config import *
from autopilot import Autopilot
from flight_core import Follower
from localization import MotionFilter


def run(seed, path=None, T=60.0, half=8.9):
    walls = np.array(
        [(-9, -8.9, -9, 9), (8.9, 9, -9, 9), (-9, 9, -half - 0.1, -half), (-9, 9, half, half + 0.1)]
    )
    w = F.World(walls, [], seed, 0.08)
    w.z = CRUISE_Z
    ap = Autopilot()
    ap.state = "look"
    ap.home = (0.0, 0.0, 0.0)
    ap.t0 = 0.0
    ap.count0 = 9
    ap.hold_until = 1e9
    ap.hold_xy = np.zeros(2)
    if path is not None:
        ap.state = "fly"
        ap.kind = "home"
        ap.goal = (*path[-1], 0.0)
        ap.follow = Follower(path, 0.0)
        ap.progress = (0.0, None)
        ap.check_at = 1e9
    rng = np.random.default_rng(seed + 50)
    a = np.linspace(-math.pi, math.pi, 180)
    R = []
    t = 0.0
    while t < T and ap.state in ("look", "fly"):
        r = F.cast(walls, *w.p[:2], a + w.p[2])
        pose = (*(w.p[:2] + rng.normal(0, 0.003, 2)), w.p[2])
        s = dict(
            t=t,
            pose=pose,
            z=w.z,
            vel=w.v + rng.normal(0, 0.015, 2),
            points=np.c_[r * np.cos(a), r * np.sin(a)],
            map=None,
            count=0,
            report=[],
            healthy=True,
            battery=1.0,
            link=True,
            abort=False,
        )
        w.move(ap.step(s), 0.05)
        t += 0.05
        R.append((*w.p, *w.v))
    return np.array(R)


class Steady(unittest.TestCase):
    def test_speed_estimate_is_unbiased_with_late_lidar(self):
        m = MotionFilter()
        t = 0.0
        for k in range(3000):
            t = k * 0.01
            m.predict(t, (0.05, 0.0))
            if k % 10 == 9:
                m.correct(t - 0.045, (0.4 * (t - 0.045), 0.0))
        self.assertAlmostEqual(m.v[0], 0.4, delta=0.01)
        self.assertAlmostEqual(m.p[0], 0.4 * t, delta=0.01)

    def test_hover_stays_put(self):
        for seed in range(4):
            a = run(seed)[200:]
            d = np.hypot(a[:, 0], a[:, 1])
            self.assertLess(math.sqrt((d**2).mean()), 0.02, seed)
            self.assertLess(d.max(), 0.05, seed)

    def test_flies_a_straight_line(self):
        for seed in range(3):
            a = run(seed, [(0.0, 0.0), (6.0, 0.0)])
            k = (a[:, 0] > 1) & (a[:, 0] < 5.5)
            self.assertGreater(k.sum(), 50)
            self.assertLess(np.abs(a[k, 1]).max(), 0.05, seed)

    def test_does_not_swing_in_a_narrow_corridor(self):

        for seed in range(4):
            a = run(seed, [(0.0, 0.0), (7.0, 0.0)], half=0.55)
            k = (a[:, 0] > 1) & (a[:, 0] < 6.5)
            self.assertGreater(k.sum(), 50)
            self.assertLess(np.abs(a[k, 1]).max(), 0.06, seed)
            self.assertLess(a[k, 4].std(), 0.05, seed)


if __name__ == "__main__":
    unittest.main()
