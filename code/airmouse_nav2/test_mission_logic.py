import unittest
import numpy as np
from mission_logic import view_goal, survey_goal
from survivor_core import MapLandmarkTracks


class MissionLogicTests(unittest.TestCase):
    def test_goal_known_free_and_facing(self):
        grid = np.zeros((100, 100), dtype=np.int16)
        p = view_goal(grid, (0, 0), 0.1, (2, 2), (3, 2))
        self.assertIsNotNone(p)
        self.assertGreaterEqual(p[0], 0)
        self.assertLess(abs(p[2]), 0.1)

    def test_unknown_and_lethal_never_selected(self):
        for val in (-1, 100):
            grid = np.full((50, 50), val, dtype=np.int16)
            self.assertIsNone(view_goal(grid, (0, 0), 0.1, (2, 2), (3, 2)))
            self.assertIsNone(survey_goal(grid, (0, 0), 0.1, (2, 2), []))

    def test_survey_skips_memory(self):
        grid = np.zeros((80, 80), dtype=np.int16)
        p = survey_goal(grid, (0, 0), 0.1, (2, 2), [(2, 2)])
        self.assertGreaterEqual(np.linalg.norm(np.array(p[:2]) - [2, 2]), 1.1)

    def test_confirmed_survivor_not_counted_twice(self):
        tr = MapLandmarkTracks()
        for i in range(8):
            tr.observe((1.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), i * 0.3, 0.95)
        self.assertEqual(len(tr.confirmed()), 1)
        for i in range(8):
            tr.observe((0.8, 0.0), (0.2, 0.0, 0.0), (0.0, 0.0, 0.0), 5 + i * 0.3, 0.95)
        self.assertEqual(len(tr.confirmed()), 1)


if __name__ == "__main__":
    unittest.main()
