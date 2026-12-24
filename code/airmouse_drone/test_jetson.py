import math
import unittest
import numpy as np
from drone_config import *
from jetson_hardware import *


def packet(cm, strength=500):
    b = bytearray(b"YY") + struct.pack("<HH", cm, strength) + b"\0\0"
    return b + bytes([sum(b) & 0xFF])


class Convert(unittest.TestCase):
    def test_level_cube_reads_gravity_up(self):
        q, w, a = imu_to_ros(0, 0, (0, 0, 0), (0, 0, -1000))
        np.testing.assert_allclose(q, (1, 0, 0, 0), atol=1e-9)
        np.testing.assert_allclose(a, (0, 0, 9.80665), atol=1e-9)

    def test_tilt_and_turn_directions(self):
        q, w, _ = imu_to_ros(0.1, 0.2, (0.1, 0.2, 0.3), (0, 0, -1000))
        o = dict(zip("wxyz", q))
        roll = math.atan2(
            2 * (o["w"] * o["x"] + o["y"] * o["z"]), 1 - 2 * (o["x"] ** 2 + o["y"] ** 2)
        )
        pitch = math.asin(2 * (o["w"] * o["y"] - o["z"] * o["x"]))
        self.assertAlmostEqual(roll, 0.1)
        self.assertAlmostEqual(pitch, -0.2)
        np.testing.assert_allclose(w, (0.1, -0.2, -0.3))

    def test_up_left_and_left_turn(self):
        self.assertEqual(velocity_to_cube(1, 2, 3, 4), (1, -2, -3, -4))
        self.assertEqual(pose_to_cube(1, 2, 3, 0.5), (1, -2, -3, -0.5))


class Sensors(unittest.TestCase):
    def test_tfmini_split_noise_and_bad_packets(self):
        bad = packet(120)
        bad[8] ^= 1
        data = b"\x01Y" + packet(48) + bad + packet(52, 20) + packet(50)
        b = bytearray(data[:7])
        got = read_tfmini(b)
        b += data[7:]
        self.assertEqual(got + read_tfmini(b), [0.48, 0.50])

    def test_scan_turns_with_mount(self):
        r = np.full(720, np.inf)
        r[360] = 2.0
        for yaw in (0, 90, -90, 180):
            out, step = turn_scan(r, -math.pi, 2 * math.pi / 720, math.radians(yaw))
            a = -math.pi + step * int(np.argmin(out))
            self.assertAlmostEqual(math.cos(a - math.radians(yaw)), 1, places=6)
            self.assertEqual(out.min(), 2.0)

    def test_camera_keeps_angles(self):
        for w, h, fov in ((640, 480, 69), (1280, 720, 69), (640, 480, 110)):
            fov = math.radians(fov)
            f = np.zeros((h, w, 3), np.uint8)
            x = int(w / 2 + math.tan(0.4) * w / 2 / math.tan(fov / 2))
            f[:, x - 3 : x + 4] = 255
            out = match_camera(f, fov)
            self.assertEqual(out.shape, (IMAGE_H, IMAGE_W, 3))
            c = np.average(np.arange(IMAGE_W), weights=out[IMAGE_H // 2, :, 0])
            a = math.atan((c - IMAGE_W / 2) / (IMAGE_W / 2 / math.tan(CAMERA_HFOV / 2)))
            self.assertAlmostEqual(a, 0.4, delta=0.012)


class Gate(unittest.TestCase):
    def flying(self):
        g = FlightGate(True)
        self.assertEqual(g.step(0, True, True, GUIDED, 0, 0.16), "takeoff")
        self.assertIsNone(g.step(1, True, True, GUIDED, 0, 0.2))
        self.assertEqual(g.step(2, True, True, GUIDED, 0, 0.45), "velocity")
        return g

    def test_bench_mode_never_moves(self):
        g = FlightGate(False)
        self.assertFalse(g.ready(True, True, GUIDED, 1.0))
        self.assertTrue(all(g.step(t, True, True, GUIDED, 0, 0.5) is None for t in range(9)))

    def test_needs_pilot_and_battery(self):
        g = FlightGate(True)
        self.assertTrue(g.ready(True, True, GUIDED, 0.9))
        for v in (
            (False, True, GUIDED, 0.9),
            (True, False, GUIDED, 0.9),
            (True, True, 5, 0.9),
            (True, True, GUIDED, None),
        ):
            self.assertFalse(g.ready(*v))
        self.assertIsNone(g.step(0, True, False, GUIDED, 0, 0.16))

    def test_pilot_takeover_is_final(self):
        g = self.flying()
        self.assertIsNone(g.step(3, True, True, 5, 0, 0.5))
        self.assertIsNone(g.step(4, True, True, GUIDED, 0, 0.5))
        self.assertFalse(g.ready(True, True, GUIDED, 0.9))

    def test_silent_autopilot_holds_then_lands(self):
        g = self.flying()
        self.assertEqual(g.step(3, True, True, GUIDED, 0.8, 0.5), "hold")
        self.assertEqual(g.step(5, True, True, GUIDED, 2.1, 0.5), "land")
        self.assertIsNone(g.step(6, True, True, GUIDED, 0, 0.5))

    def test_finish_and_failed_takeoff_land(self):
        self.assertEqual(self.flying().step(3, False, True, GUIDED, 0, 0.18), "land")
        g = FlightGate(True)
        g.step(0, True, True, GUIDED, 0, 0.16)
        self.assertEqual(g.step(6.1, True, True, GUIDED, 0, 0.17), "land")


if __name__ == "__main__":
    unittest.main()
