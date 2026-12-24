import itertools
import json
import math
import unittest
from pathlib import Path
import numpy as np
from rescue_paths import grid_box, plan_rescue, shortest_order
from search_planner import lookup

D = Path(__file__).with_name("tests_data")


def real():
    d = np.load(D / "complete_run_map.npz")
    s = json.loads((D / "complete_run_survivors.json").read_text())["survivors"]
    return d["g"], tuple(d["o"]), float(d["res"]), s


class GridBoxTests(unittest.TestCase):
    def test_launch_pad_is_first_box(self):
        self.assertEqual(grid_box(0, 0, (0.625, 0.625)), "A1")

    def test_column_is_x_and_row_is_y(self):
        self.assertEqual(grid_box(6.91, 7.509, (0.625, 0.625)), "H9")

    def test_outside_arena_is_not_given_a_box(self):
        self.assertIsNone(grid_box(-2, 0, (0.625, 0.625)))


class OrderTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0, 10, (7, 2))
        d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
        cost = lambda o: sum(d[a, b] for a, b in zip((0,) + o, o))
        best = min(cost(o) for o in itertools.permutations(range(1, 7)))
        self.assertAlmostEqual(cost(tuple(shortest_order(d))), best)


class RealMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g, cls.o, cls.r, cls.s = real()
        cls.plan = plan_rescue(cls.g, cls.o, cls.r, (0.0, 0.0), cls.s)

    def test_every_survivor_has_a_path_ending_beside_them(self):
        self.assertEqual(set(self.plan["each"]), {1, 2, 3, 4, 5, 6})
        for s in self.s:
            p = self.plan["each"][s["id"]]["path"]
            self.assertLess(math.dist(p[-1], (s["x"], s["y"])), 0.9)
            self.assertLess(math.dist(p[0], (0, 0)), 0.15)

    def test_paths_never_cross_a_wall_or_unknown(self):
        for p in [v["path"] for v in self.plan["each"].values()] + [self.plan["tour"]["path"]]:
            for a, b in zip(p, p[1:]):
                t = np.linspace(0, 1, max(2, int(math.dist(a, b) / 0.03)))
                v = lookup(
                    self.g, self.o, self.r, a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
                )
                self.assertTrue(((v >= 0) & (v < 65)).all())

    def test_length_is_path_length_and_tour_visits_all_once(self):
        t = self.plan["tour"]
        self.assertEqual(sorted(t["order"]), [1, 2, 3, 4, 5, 6])
        self.assertAlmostEqual(
            t["length_m"],
            sum(math.dist(a, b) for a, b in zip(t["path"], t["path"][1:])),
            delta=0.02,
        )
        self.assertLess(t["length_m"], 2 * sum(v["length_m"] for v in self.plan["each"].values()))
        self.assertGreaterEqual(
            t["length_m"], max(v["length_m"] for v in self.plan["each"].values()) - 0.5
        )


class UnreachableTests(unittest.TestCase):
    def test_sealed_survivor_is_reported_not_faked(self):
        g = np.zeros((60, 60), np.int16)
        g[:, 30] = 100
        p = plan_rescue(
            g, (0, 0), 0.1, (1.0, 1.0), [dict(id=1, x=2.0, y=4.0), dict(id=2, x=5.0, y=4.0)]
        )
        self.assertIn(1, p["each"])
        self.assertNotIn(2, p["each"])
        self.assertEqual(p["unreachable"], [2])
        self.assertEqual(p["tour"]["order"], [1])

    def test_no_survivors_yet(self):
        p = plan_rescue(np.zeros((30, 30)), (0, 0), 0.1, (1.0, 1.0), [])
        self.assertIsNone(p["tour"])


if __name__ == "__main__":
    unittest.main()
