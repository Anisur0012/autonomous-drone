import math
import unittest
from pathlib import Path
import numpy as np
from drone_config import *
from localization import LidarOdometry, HeightFilter, level_scan
from flight_core import shield, costmap, plan
from flight_sim import fly, World, load

ARENA = str(Path(__file__).resolve().parent.parent / "airmouse_nav2/arena_mission.sdf")
ANG = np.arange(500) * 2 * math.pi / 500 - math.pi


class Positioning(unittest.TestCase):
    def test_tilt_does_not_create_false_walls(self):

        h = CRUISE_Z + LIDAR_Z
        p = math.radians(6)
        drop = np.sin(p) * np.cos(ANG)
        r = np.where(drop > 0.01, h / np.maximum(drop, 0.01), np.inf)
        self.assertEqual(len(level_scan(r, ANG, 0, p, CRUISE_Z)), 0)

    def test_level_wall_keeps_its_distance(self):
        r = np.where(np.abs(ANG) < 0.5, 2 / np.cos(ANG), np.inf)
        q = level_scan(r, ANG, 0, 0, CRUISE_Z)
        self.assertTrue(np.allclose(q[:, 0], 2, atol=1e-6))

    def test_tracks_flight_without_controller_position(self):
        walls, _ = load(ARENA)
        w = World(walls, [], 1)
        w.z = CRUISE_Z
        o = LidarOdometry()
        g = 0.0
        for i in range(260):
            t = i * 0.1
            o.update(t, level_scan(w.scan(), w.angles, *w.tilt(), w.z), w.gyro - g)
            g = w.gyro
            v = (0, 0.4) if t < 4 else (0.0, 0)
            for _ in range(2):
                w.move((v[0], v[1], 0, 0.5 if t > 4 and t < 16 else 0, True), 0.05)
        w.scan()
        self.assertLess(math.dist(o.pose[:2], w.p[:2]), 0.10)
        self.assertLess(abs(math.remainder(o.pose[2] - w.p[2], 2 * math.pi)), 0.06)

    def test_height_ignores_a_box_passing_below(self):
        f = HeightFilter()
        for i in range(20):
            f.update(i * 0.1, 0.6 + TFMINI_Z, 0, 0)
        for i in range(20, 40):
            z = f.update(i * 0.1, 0.25 + TFMINI_Z, 0, 0)
        self.assertAlmostEqual(z, 0.6, delta=0.06)
        for i in range(40, 60):
            z = f.update(i * 0.1, 0.6 + TFMINI_Z, 0, 0)
        self.assertAlmostEqual(z, 0.6, delta=0.06)


class Shield(unittest.TestCase):
    wall = lambda self, d: np.c_[np.full(41, d), np.linspace(-1, 1, 41)]

    def test_stops_before_wall(self):
        self.assertLessEqual(shield((0.6, 0), self.wall(RADIUS + MARGIN))[0], 0.01)

    def test_backs_off_when_too_close(self):
        self.assertLess(shield((0, 0), self.wall(RADIUS + 0.02))[0], -0.05)

    def test_allows_sliding_along_wall(self):
        self.assertGreater(shield((0.0, 0.5), self.wall(RADIUS + MARGIN + 0.03))[1], 0.4)

    def test_free_space_unchanged(self):
        self.assertTrue(np.allclose(shield((0.4, 0.1), self.wall(5.0)), (0.4, 0.1)))


class Planning(unittest.TestCase):
    def test_starts_even_when_touching_inflated_wall(self):

        g = np.zeros((60, 60), np.int16)
        g[:, 30] = 100
        c = costmap(g, 0.1, 0.38)
        self.assertIsNotNone(plan(c, (0, 0), 0.1, (2.75, 3.0), (0.8, 0.8)))

    def test_no_route_through_wall(self):
        g = np.zeros((60, 60), np.int16)
        g[:, 30] = 100
        self.assertIsNone(plan(costmap(g, 0.1, 0.38), (0, 0), 0.1, (1.0, 3.0), (5.0, 3.0)))


class Failsafes(unittest.TestCase):
    def run_with(self, ev, limit=200):
        return fly(ARENA, 3, limit, events=ev)

    def test_abort_lands_at_once(self):
        r = self.run_with(lambda t, s, w: s.update(abort=t > 20))
        self.assertEqual((r["mode"], r["state"]), ("aborted", "done"))
        self.assertLess(r["time"], 30)
        self.assertEqual(r["touches"], 0)

    def test_low_battery_returns_home(self):
        r = self.run_with(lambda t, s, w: s.update(battery=0.2 if t > 25 else 1.0))
        self.assertEqual(r["state"], "done")
        self.assertLess(r["land_err"], 0.3)

    def test_link_loss_returns_home(self):
        r = self.run_with(lambda t, s, w: s.update(link=t < 25))
        self.assertEqual(r["state"], "done")
        self.assertLess(r["land_err"], 0.3)

    def test_lost_position_lands(self):
        r = self.run_with(lambda t, s, w: s.update(healthy=s["healthy"] and t < 20))
        self.assertEqual(r["state"], "done")
        self.assertIn("position lost", r["detail"].lower())

    def test_brief_position_loss_continues(self):
        r = self.run_with(lambda t, s, w: s.update(healthy=s["healthy"] and not 20 < t < 21.5), 45)
        self.assertNotEqual(r["state"], "done")
        self.assertEqual(r["touches"], 0)


if __name__ == "__main__":
    unittest.main()
