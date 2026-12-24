import math
import unittest
from pathlib import Path
import numpy as np
from search_planner import Coverage, inflate, reachable, next_view, approach_view, Leads

RES = 0.1


def box_room():
    g = np.zeros((40, 60), np.int16)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 100
    g[0:27, 30] = 100
    return g


def failed_run():
    d = np.load(Path(__file__).with_name("tests_data") / "failed_run_map.npz")
    hx, hy = d["home"]
    return d["g"].astype(np.int16), (-hx * RES, -hy * RES)


class ReachTests(unittest.TestCase):
    def test_start_against_wall_still_has_exits(self):
        g = box_room()
        d = reachable(inflate(g, RES, 0.38), (0, 0), RES, (0.35, 2.0))
        self.assertTrue(np.isfinite(d[20, 20]))

    def test_unknown_and_walls_not_reachable(self):
        g = box_room()
        g[:, 45:] = -1
        d = reachable(inflate(g, RES, 0.38), (0, 0), RES, (1.5, 2.0))
        self.assertFalse(np.isfinite(d[20, 50]))
        self.assertFalse(np.isfinite(d[10, 30]))


class CoverageTests(unittest.TestCase):
    def test_wall_blocks_camera_even_when_near(self):
        g = box_room()
        c = Coverage()
        c.mark(g, (0, 0), RES, (2.4, 1.0, 0.0))
        u = c.unseen(g, (0, 0), RES)
        self.assertFalse(u[10, 27])
        self.assertTrue(u[10, 35])

    def test_behind_robot_is_not_seen(self):
        g = box_room()
        c = Coverage()
        c.mark(g, (0, 0), RES, (1.5, 1.0, 0.0))
        self.assertTrue(c.unseen(g, (0, 0), RES)[10, 8])

    def test_memory_survives_map_origin_shift(self):
        g = box_room()
        c = Coverage()
        c.mark(g, (0, 0), RES, (1.0, 1.0, 0.0))
        bigger = np.pad(g, ((0, 0), (10, 0)), constant_values=-1)
        self.assertFalse(c.unseen(bigger, (-1.0, 0), RES)[10, 30])


class NextViewTests(unittest.TestCase):
    def test_failed_run_still_offers_goals_into_both_unexplored_rooms(self):
        g, o = failed_run()
        cost = inflate(g, RES, 0.38)
        c = Coverage()
        pose = (13.4, 0.0, 0.0)
        goals = []
        for _ in range(130):
            v = next_view(g, o, RES, cost, o, RES, pose, c)
            if v is None:
                break
            d = reachable(cost, o, RES, pose[:2])
            ix = int((v[0] - o[0]) / RES)
            iy = int((v[1] - o[1]) / RES)
            self.assertTrue(np.isfinite(d[iy, ix]), "goal must be reachable known-free space")
            pose = v[:3]
            goals.append(pose)
            c.mark(g, o, RES, pose)

        def looked(x, y):
            return c.seen_at(x, y)

        self.assertTrue(looked(8.1, 0.7) or looked(8.1, 0.45), "lower room opening inspected")

        self.assertTrue(looked(10.0, 13.7) or looked(12.3, 13.7), "upper right passage inspected")
        self.assertTrue(looked(6.9, 6.6), "centre room inspected")
        self.assertLess(len(goals), 130, "search terminates")

    def test_failed_goal_is_retried_after_cooldown_not_blacklisted(self):
        g = box_room()
        cost = inflate(g, RES, 0.38)
        c = Coverage()
        v = next_view(g, (0, 0), RES, cost, (0, 0), RES, (1.5, 1.0, 0.0), c)
        w = next_view(g, (0, 0), RES, cost, (0, 0), RES, (1.5, 1.0, 0.0), c, blocked=[v[:2]])
        self.assertGreater(math.dist(v[:2], w[:2]), 0.5)
        self.assertEqual(v, next_view(g, (0, 0), RES, cost, (0, 0), RES, (1.5, 1.0, 0.0), c))


class ApproachTests(unittest.TestCase):
    def test_standoff_is_reachable_and_not_through_wall(self):
        g = box_room()
        cost = inflate(g, RES, 0.38)
        v = approach_view(g, (0, 0), RES, cost, (0, 0), RES, (2.0, 1.0), (3.7, 1.0))
        self.assertIsNotNone(v)
        self.assertGreater(v[0], 3.2)
        a = math.atan2(1.0 - v[1], 3.7 - v[0])
        self.assertLess(abs(math.atan2(math.sin(a - v[2]), math.cos(a - v[2]))), 0.05)

    def corridor(self):
        g = np.full((13, 100), 0, np.int16)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 100
        return g

    def test_standoff_well_inside_tracker_confirmation_range(self):
        g = self.corridor()
        cost = inflate(g, RES, 0.38)
        v = approach_view(g, (0, 0), RES, cost, (0, 0), RES, (1.0, 0.65), (8.8, 0.65))
        self.assertLessEqual(math.dist(v[:2], (8.8, 0.65)), 1.6)

    def test_retry_uses_a_clearly_different_vantage(self):
        g = self.corridor()
        cost = inflate(g, RES, 0.38)
        k = ((0, 0), RES)
        v = approach_view(g, *k, cost, *k, (1.0, 0.65), (8.8, 0.65))
        w = approach_view(g, *k, cost, *k, (1.0, 0.65), (8.8, 0.65), [v])
        self.assertTrue(w is None or math.dist(v[:2], w[:2]) >= 0.6)


class LeadTests(unittest.TestCase):
    def obs(self, x, y, conf, fused=True):
        return dict(x=x, y=y, confidence=conf, fused=fused, id=None)

    def test_wall_false_positive_ignored(self):
        l = Leads()
        for t in range(6):
            l.add([self.obs(5, 5, 0.79, False)], t * 0.3, (4, 4))
        self.assertIsNone(l.best(2.0, (4, 4), []))

    def test_failed_approach_is_remembered_and_retried(self):
        l = Leads()
        for t in range(4):
            l.add([self.obs(6.9, 7.4, 0.94)], t * 0.3, (4.8, 4.0))
        a = l.best(1.0, (4.8, 4.0), [])
        self.assertIsNotNone(a)
        l.failed(a, 1.0, reached=False)
        self.assertIsNone(l.best(5.0, (4.8, 4.0), []))
        self.assertIsNotNone(l.best(60.0, (4.8, 4.0), []))

    def test_confirmed_survivor_closes_lead(self):
        l = Leads()
        for t in range(4):
            l.add([self.obs(6.9, 7.4, 0.94)], t * 0.3, (6, 6))
        self.assertIsNone(l.best(1.5, (6, 6), [{"x": 6.7, "y": 7.5}]))


if __name__ == "__main__":
    unittest.main()
