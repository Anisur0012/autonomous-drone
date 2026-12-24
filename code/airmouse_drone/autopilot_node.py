import json
import math
import os
from pathlib import Path
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
from sensor_msgs.msg import BatteryState, Image, LaserScan
from std_msgs.msg import Bool, Int32, String, Empty
from autopilot import Autopilot
from drone_config import *
from perception_node import sec, spin


class Pilot(Node):
    def __init__(self):
        super().__init__("drone_autopilot")
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.ap = Autopilot()
        self.odom = None
        self.recent = []
        self.points = None
        self.scan_t = -9
        self.map = None
        self.count = 0
        self.report = []
        self.battery = 1.0
        self.batt_t = None
        self.image_t = -9
        self.link_t = None
        self.abort = False
        self.hardware = os.environ.get("AIRMOUSE_HARDWARE") == "1"
        self.cleared = not self.hardware
        self.logged = 0
        self.pub_t = -9
        self.path_seen = None
        self.cmd = self.create_publisher(Twist, "/drone/setpoint", 10)
        self.arm = self.create_publisher(Bool, "/drone/arm", 10)
        self.status = self.create_publisher(String, "/mission/status", q)
        self.loc = self.create_publisher(Bool, "/mission/localization_ok", q)
        self.plan = self.create_publisher(RosPath, "/plan", 1)
        self.ready = self.create_publisher(Bool, "/mission/ready", q)
        s = self.create_subscription
        sq = qos_profile_sensor_data
        s(Odometry, "/odom", self.on_odom, 10)
        s(LaserScan, "/scan", self.on_scan, sq)
        s(OccupancyGrid, "/map", self.on_map, q)
        s(Int32, "/survivors/count", self.on_count, q)
        s(String, "/survivors/report", self.on_report, q)
        s(String, "/survivors/candidates", self.on_candidates, 10)
        s(Image, "/vision/annotated", self.on_image, sq)
        s(BatteryState, "/battery", self.on_battery, 10)
        s(Bool, "/mission/abort", self.on_abort, 10)
        s(Empty, "/gcs/heartbeat", self.on_link, 10)
        if self.hardware:
            s(Bool, "/drone/ready", lambda m: setattr(self, "cleared", m.data), 10)
        self.file = Path(os.environ["AIRMOUSE_RUN_LOG"]) / "mission.json"
        self.create_timer(0.05, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, m):
        p = m.pose.pose
        self.odom = (
            sec(m.header.stamp),
            (p.position.x, p.position.y, 2 * math.atan2(p.orientation.z, p.orientation.w)),
            p.position.z,
            np.array([m.twist.covariance[0], m.twist.covariance[1]]),
        )
        self.recent = (self.recent + [self.odom])[-25:]

    def on_scan(self, m):
        r = np.asarray(m.ranges, float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        k = np.isfinite(r)
        self.points = np.c_[r[k] * np.cos(a[k]), r[k] * np.sin(a[k])]
        self.scan_t = sec(m.header.stamp)

    def on_map(self, m):
        self.map = (
            np.asarray(m.data, np.int16).reshape(m.info.height, m.info.width),
            (m.info.origin.position.x, m.info.origin.position.y),
            m.info.resolution,
        )

    def on_count(self, m):
        self.count = m.data

    def on_report(self, m):
        self.report = json.loads(m.data)["survivors"]

    def on_candidates(self, m):
        if self.odom and self.ap.state in ("fly", "look", "choose"):
            self.ap.leads.add(json.loads(m.data), self.now(), self.odom[1][:2])

    def on_battery(self, m):
        self.battery = m.percentage

    def on_abort(self, m):
        self.abort = self.abort or m.data

    def on_link(self, m):
        self.link_t = self.now()

    def on_image(self, m):
        self.image_t = self.now()
        t = sec(m.header.stamp)
        if self.map is None or not self.recent or self.ap.state not in ("fly", "look", "choose"):
            return
        o = min(self.recent, key=lambda o: abs(o[0] - t))
        if abs(o[0] - t) < 0.12:
            self.ap.coverage.mark(*self.map, o[1])

    def tick(self):
        n = self.now()
        ok = (
            self.odom is not None
            and self.points is not None
            and n - self.odom[0] < 0.45
            and n - self.scan_t < 0.45
        )
        self.loc.publish(Bool(data=bool(ok)))
        camera = n - self.image_t < 3.0
        self.ready.publish(Bool(data=bool(ok and camera and self.map is not None)))
        if self.odom is None:
            return

        t, p, z, v = self.odom
        lag = min(0.25, max(0.0, n - t))
        pose = (p[0] + v[0] * lag, p[1] + v[1] * lag, p[2])
        healthy = ok and (camera and self.cleared or self.ap.state != "ground")
        out = self.ap.step(
            dict(
                t=n,
                pose=pose,
                z=z,
                vel=v,
                points=self.points,
                map=self.map,
                count=self.count,
                report=self.report,
                healthy=healthy,
                battery=self.battery,
                link=self.link_t is None or n - self.link_t < 4.0,
                abort=self.abort,
            )
        )
        m = Twist()
        m.linear.x, m.linear.y, m.linear.z, m.angular.z = map(float, out[:4])
        self.cmd.publish(m)
        self.arm.publish(Bool(data=bool(out[4])))
        while self.logged < len(self.ap.log):
            self.get_logger().info(
                f"{self.ap.elapsed():.0f}s {self.ap.log[self.logged][1]} | at ({pose[0]:.2f},{pose[1]:.2f},{z:.2f}) found={self.count}"
            )
            self.logged += 1
        if self.ap.path is not self.path_seen:
            self.path_seen = self.ap.path
            r = RosPath()
            r.header.frame_id = "map"
            r.header.stamp = self.get_clock().now().to_msg()
            for x, y in self.ap.path or [pose[:2]]:
                s = PoseStamped()
                s.header = r.header
                s.pose.position.x, s.pose.position.y, s.pose.orientation.w = float(x), float(y), 1.0
                r.poses.append(s)
            self.plan.publish(r)
        if n - self.pub_t > 0.5 or self.ap.state == "done" and self.pub_t < self.ap.finished:
            self.pub_t = n
            h = self.ap.home or (0.0, 0.0, 0.0)
            d = dict(
                status=self.ap.mode,
                phase="terminal" if self.ap.state == "done" else self.ap.state,
                survivors=self.count,
                goal=TARGET,
                elapsed_sim_seconds=round(self.ap.elapsed(), 2),
                home=h[:2],
                home_distance_m=round(math.dist(pose[:2], h[:2]), 3),
                detail=self.ap.detail,
                detections=self.report,
                height_m=round(z, 2),
                battery=round(self.battery, 3),
                position_ok=bool(ok),
            )
            self.status.publish(String(data=json.dumps(d)))
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=2))
            tmp.replace(self.file)


if __name__ == "__main__":
    spin(Pilot)
