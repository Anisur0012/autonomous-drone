import json
import math
import os
from pathlib import Path
import numpy as np
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from ros_gz_interfaces.msg import Contacts
from flight_sim import gap, load
from perception_node import sec, spin
from drone_config import *


class Judge(Node):
    def __init__(self):
        super().__init__("judge")
        here = Path(__file__).resolve().parent
        self.walls, self.dolls = load(here / "arena_drone.sdf")
        self.file = Path(os.environ["AIRMOUSE_RUN_LOG"]) / "judge.json"
        self.csv = (self.file.parent / "flight.csv").open("w")
        self.csv.write("t,x,y,yaw,z,gap,set_vx,set_vy,est_x,est_y\n")
        self.sp = (0.0, 0.0)
        self.e = (0.0, 0.0)
        self.start = None
        self.truth = None
        self.est = None
        self.hist = []
        self.touches = 0
        self.last = -9
        self.where = []
        self.min = 9.0
        self.err = 0.0
        self.metres = 0.0
        self.vmax = 0.0
        self.report = []
        self.prev = None
        self.tilt = 0.0
        self.pub = self.create_publisher(String, "/trial/judge", 1)
        s = self.create_subscription
        s(Odometry, "/truth", self.on_truth, 10)
        s(Odometry, "/odom", self.on_est, 10)
        s(Contacts, "/touch", self.on_touch, 10)
        s(
            String,
            "/survivors/report",
            lambda m: setattr(self, "report", json.loads(m.data)["survivors"]),
            1,
        )
        self.create_timer(1.0, self.save)
        s(Twist, "/drone/setpoint", lambda m: setattr(self, "sp", (m.linear.x, m.linear.y)), 1)

    def on_truth(self, m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
        t = sec(m.header.stamp)
        if self.start is None:
            self.start = (p.x, p.y)
        q = (p.x - self.start[0], p.y - self.start[1], yaw)
        self.tilt = max(self.tilt, 2 * math.asin(min(1, math.hypot(o.x, o.y))))
        if self.prev:
            d = math.dist(self.prev[1][:2], q[:2])
            self.metres += d
            if t > self.prev[0]:
                self.vmax = max(self.vmax, d / (t - self.prev[0]))
        self.prev = (t, q)
        self.hist = (self.hist + [(t, q)])[-40:]
        g = gap(self.walls, q)
        self.min = min(self.min, g)
        self.z = p.z
        self.csv.write(
            f"{t:.2f},{q[0]:.3f},{q[1]:.3f},{yaw:.3f},{p.z:.3f},{g:.3f},{self.sp[0]:.3f},{self.sp[1]:.3f},{self.e[0]:.3f},{self.e[1]:.3f}\n"
        )

    def on_est(self, m):
        t = sec(m.header.stamp)
        self.e = (m.pose.pose.position.x, m.pose.pose.position.y)
        if self.hist:
            a = min(self.hist, key=lambda h: abs(h[0] - t))
            if abs(a[0] - t) < 0.04:
                self.err = max(
                    self.err, math.dist(a[1][:2], (m.pose.pose.position.x, m.pose.pose.position.y))
                )

    def on_touch(self, m):
        for c in m.contacts:
            n = [c.collision1.name, c.collision2.name]
            other = [x for x in n if "airmouse_drone" not in x]
            if other and not any(k in other[0] for k in ("floor", "home_pad")):
                t = sec(m.header.stamp)
                if t - self.last > 1.0:
                    self.touches += 1
                    self.where.append(
                        dict(
                            t=round(t, 1),
                            what=other[0],
                            at=[round(v, 2) for v in self.prev[1]] if self.prev else None,
                        )
                    )
                self.last = t

    def save(self):
        if not self.prev:
            return
        self.csv.flush()
        s = [min(math.dist((q["x"], q["y"]), d) for d in self.dolls) for q in self.report]
        d = dict(
            wall_touches=self.touches,
            touch_list=self.where[-10:],
            smallest_gap_cm=round(100 * self.min, 1),
            position_error_max_cm=round(100 * self.err, 1),
            survivor_errors_cm=[round(100 * v, 1) for v in s],
            distance_m=round(self.metres, 1),
            top_speed=round(self.vmax, 2),
            max_tilt_deg=round(math.degrees(self.tilt), 1),
            true_distance_from_home_cm=round(100 * math.hypot(*self.prev[1][:2]), 1),
            true_height_m=round(self.z, 2),
        )
        self.pub.publish(String(data=json.dumps(d)))
        t = self.file.with_suffix(".tmp")
        t.write_text(json.dumps(d, indent=1))
        t.replace(self.file)


if __name__ == "__main__":
    spin(Judge)
