import math
import unittest
import numpy as np
from drone_config import *
from flight_sim import cast
from survivor_core import MapLandmarkTracks, project_lidar
import tracker

ANG = np.arange(500) * 2 * math.pi / 500 - math.pi
F = IMAGE_W / 2 / math.tan(CAMERA_HFOV / 2)


def view(d, turn=0.0, wall=0.55):
    c, s = abs(math.cos(turn)), abs(math.sin(turn))
    parts = [
        (0, 0, 0.2, 0.36),
        (-math.sin(turn) * 0.235, math.cos(turn) * 0.235, 0.14, 0.10),
        (math.sin(turn) * 0.235, -math.cos(turn) * 0.235, 0.14, 0.10),
    ]
    r = []
    for x, y, a, b in parts:
        w, h = a * c + b * s, a * s + b * c
        r.append((d + x - w / 2, d + x + w / 2, y - h / 2, y + h / 2))
    r.append((d + wall, d + wall + 0.05, -3, 3))
    scan = cast(np.array(r), 0, 0, ANG) + np.random.default_rng(1).normal(0, 0.015, 500)
    z = d - CAMERA_X
    half = 0.285 * c + 0.10 * s
    return scan, (
        IMAGE_W / 2 - F * half / z,
        IMAGE_H / 2 - F * (1.005 - CRUISE_Z - CAMERA_Z) / z,
        IMAGE_W / 2 + F * half / z,
        min(IMAGE_H, IMAGE_H / 2 + F * (CRUISE_Z + CAMERA_Z) / z),
    )


class Detection(unittest.TestCase):
    def test_confirms_dummy_seen_with_both_arms(self):
        for d in (1.1, 1.25, 1.5, 1.9):
            for turn in (0, math.pi / 2):
                r, b = view(d, turn)
                p = project_lidar(
                    b, IMAGE_W, IMAGE_H, r, -math.pi, 2 * math.pi / 500, 0.05, 12, strict=True
                )
                self.assertIsNotNone(p, (d, turn))
                self.assertLess(math.dist(p, (d, 0)), 0.12)

    def test_steady_five_hertz_sightings_confirm(self):

        t = MapLandmarkTracks(confirmations=4, merge_radius=1.1)
        got = [
            t.observe((1.3, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), k * 0.2, 0.95)
            for k in range(10)
        ]
        self.assertIn(1, got[:7])

    def test_scattered_sightings_do_not_confirm(self):
        t = MapLandmarkTracks(confirmations=4, merge_radius=1.1)
        self.assertEqual(
            {
                t.observe(
                    (1.3 + 0.8 * (k % 2), 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), k * 0.2, 0.95
                )
                for k in range(14)
            },
            {None},
        )

    def test_plain_wall_is_not_a_survivor(self):
        r = cast(np.array([(1.3, 1.35, -3, 3)]), 0, 0, ANG)
        _, b = view(1.3)
        self.assertIsNone(
            project_lidar(
                b, IMAGE_W, IMAGE_H, r, -math.pi, 2 * math.pi / 500, 0.05, 12, strict=True
            )
        )

    def test_own_propeller_guards_are_ignored(self):
        for b in ((0, 0, 95.9, 101.1), (0.04, 0, 95.1, 101.3), (384.5, 0, 480, 100.9)):
            self.assertFalse(tracker.plausible_survivor_box(b, 480, 300), b)

    def test_real_dummy_boxes_still_count(self):
        for b in (
            (239.9, 32.3, 371.6, 277.5),
            (113.5, 52.7, 238.3, 292.8),
            (57.9, 88, 131.8, 204),
            (44.9, 102.4, 84.2, 212.3),
        ):
            self.assertTrue(tracker.plausible_survivor_box(b, 480, 300), b)


if __name__ == "__main__":
    unittest.main()
