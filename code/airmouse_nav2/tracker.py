from collections import deque
import json
import math
import os
from pathlib import Path
import sys

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Int32, Bool
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener, TransformException
from survivor_core import MapLandmarkTracks, project_lidar, world_point


def plausible_survivor_box(bbox, width, height):
    x1, y1, x2, y2 = map(float, bbox)
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 15 or not all(map(math.isfinite, (x1, y1, x2, y2))):
        return False
    if y1 <= 3 and y2 >= height - 3:
        return False
    if x1 <= 3 and x2 >= width - 3:
        return False
    return 0.12 <= w / h <= 0.95


def secs(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class Tracker(Node):
    def __init__(self):
        super().__init__("airmouse_survivor_tracker")
        self.scans = deque(maxlen=150)
        self.odom = deque(maxlen=300)
        self.tracks = MapLandmarkTracks(confirmations=4, merge_radius=1.10)
        self.correction = None
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.markers = self.create_publisher(MarkerArray, "/survivors/markers", q)
        self.count = self.create_publisher(Int32, "/survivors/count", q)
        self.report = self.create_publisher(String, "/survivors/report", q)
        self.log_path = (
            Path(os.environ["AIRMOUSE_RUN_LOG"]) / "survivors.json"
            if os.environ.get("AIRMOUSE_RUN_LOG")
            else None
        )
        self.last_saved = None
        self.last_diag = -1.0
        self.localization_ok = False
        self.candidates = self.create_publisher(String, "/survivors/candidates", 10)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(String, "/vision/detections", self.detections, 10)
        self.create_subscription(Bool, "/mission/localization_ok", self.on_localization, q)
        self.create_timer(1.0, self.publish)

    def on_localization(self, msg):
        self.localization_ok = msg.data

    def on_scan(self, msg):

        self.scans.append(msg)

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        h = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom.append(
            (
                secs(msg.header.stamp),
                (p.x, p.y, h),
                abs(msg.twist.twist.linear.x),
                abs(msg.twist.twist.angular.z),
            )
        )

    def refresh_correction(self):
        try:
            t = self.buffer.lookup_transform("map", "odom", Time())
            p, q = t.transform.translation, t.transform.rotation
            self.correction = (
                p.x,
                p.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
            )
        except TransformException:
            pass
        return self.correction

    def detections(self, msg):
        try:
            d = json.loads(msg.data)
            stamp = d["stamp"]["sec"] + d["stamp"]["nanosec"] * 1e-9
        except (ValueError, KeyError, TypeError):
            return
        if not self.localization_ok or not d.get("detections") or not self.scans or not self.odom:
            return
        scan = min(self.scans, key=lambda s: abs(secs(s.header.stamp) - stamp))
        st = secs(scan.header.stamp)
        if abs(st - stamp) > 0.16:
            if stamp - self.last_diag >= 1.0:
                self.last_diag = stamp
                self.get_logger().warn(
                    f"Detection rejected: camera/LiDAR timestamp delta {abs(st - stamp):.3f}s"
                )
            return
        o = min(self.odom, key=lambda p: abs(p[0] - st))
        if abs(o[0] - st) > 0.10 or self.refresh_correction() is None:
            if stamp - self.last_diag >= 1.0:
                self.last_diag = stamp
                self.get_logger().warn(
                    "Detection rejected: no synchronized odometry or map transform"
                )
            return
        raw_pose = o[1]
        recent = [p for p in self.odom if st - 0.40 <= p[0] <= st + 0.05]
        stationary = (
            len(recent) >= 3
            and math.dist(recent[0][1][:2], recent[-1][1][:2]) < 0.035
            and abs(
                math.atan2(
                    math.sin(recent[0][1][2] - recent[-1][1][2]),
                    math.cos(recent[0][1][2] - recent[-1][1][2]),
                )
            )
            < 0.075
            and o[2] < 0.07
            and o[3] < 0.15
        )
        candidates = []
        for b in d["detections"]:
            confidence = b.get("confidence", 0)
            if b.get("class") != "survivor_dummy" or confidence < 0.50:
                continue
            if not plausible_survivor_box(b["xyxy"], d.get("width", 640), d.get("height", 480)):
                continue
            args = (
                b["xyxy"],
                d.get("width", 640),
                d.get("height", 480),
                scan.ranges,
                scan.angle_min,
                scan.angle_increment,
                scan.range_min,
                scan.range_max,
            )
            near = project_lidar(*args, strict=True) if confidence >= 0.65 else None

            moving_ok = (
                confidence >= 0.85
                and abs(st - stamp) <= 0.10
                and abs(o[0] - st) <= 0.08
                and o[2] <= 0.30
                and o[3] <= 0.20
                and len(recent) >= 3
                and max(p[3] for p in recent) <= 0.20
            )
            close = near if stationary or moving_ok else None
            local = near or project_lidar(*args)
            fused = local is not None
            if local is None:
                x1, y1, x2, y2 = map(float, b["xyxy"])
                width = d.get("width", 640)
                height = d.get("height", 480)
                if confidence < 0.65 or y2 - y1 < 10:
                    continue
                f = width / (2 * math.tan(0.7))
                depth = min(7.0, max(0.5, f * 1.005 / (y2 - y1)))
                local = (depth + 0.11, -((x1 + x2) / 2 - width / 2) * depth / f)
            raw_anchor = world_point(local, raw_pose)
            point = world_point(raw_anchor, self.correction)
            if close is not None:
                number = self.tracks.observe(local, raw_pose, self.correction, stamp, confidence)
                if number is not None:
                    t = next(t for t in self.tracks.confirmed() if t["id"] == number)
                    self.get_logger().info(
                        f"Confirmed survivor {number:02}: fixed map anchor {t['position']}; odom evidence {raw_anchor}"
                    )
            known = self.tracks.known(point, raw_anchor)
            if known is not None:
                point = known["position"]
            if confidence >= 0.65:
                candidates.append(
                    {
                        "x": point[0],
                        "y": point[1],
                        "confidence": confidence,
                        "fused": fused,
                        "close": near is not None or (fused and math.hypot(*local) <= 2.05),
                        "stationary": stationary,
                        "id": known["id"] if known else None,
                    }
                )
                if stamp - self.last_diag >= 1.0:
                    self.last_diag = stamp
                    self.get_logger().info(
                        f"Vision score {confidence:.2f}; fused={fused}; near={near is not None}; stopped={stationary}; moving_evidence={moving_ok and near is not None}; pose={raw_pose}; box={b['xyxy']}"
                    )
        if candidates:
            m = String()
            m.data = json.dumps(candidates)
            self.candidates.publish(m)
        self.publish()

    def publish(self):
        array = MarkerArray()
        items = []
        correction = self.refresh_correction()
        if correction is None:
            return
        for t in self.tracks.confirmed():
            i = t["id"]
            x, y = t["position"]
            items.append(
                {
                    "id": i,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "confidence": round(t["confidence"], 3),
                    "peak_confidence": round(t.get("peak_confidence", t["confidence"]), 3),
                    "confirmed_at_sim_s": round(t.get("confirmed_at", t["last"]), 3),
                }
            )
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = "survivor"
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = x
            m.pose.position.y = y
            m.pose.position.z = 0.24
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.45
            m.scale.z = 0.35
            m.color.r = 1.0
            m.color.g = 0.45
            m.color.b = 0.10
            m.color.a = 1.0
            array.markers.append(m)
            label = Marker()
            label.header = m.header
            label.ns = "survivor_label"
            label.id = i
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = x
            label.pose.position.y = y
            label.pose.position.z = 0.65
            label.pose.orientation.w = 1.0
            label.scale.z = 0.30
            label.color.r = 0.12
            label.color.g = 0.22
            label.color.b = 0.55
            label.color.a = 1.0
            label.text = f"S{i:02} | {t['confidence']:.0%}"
            array.markers.append(label)
        self.markers.publish(array)
        out = Int32()
        out.data = len(items)
        self.count.publish(out)
        report = String()
        payload = {"confirmed": len(items), "target": 6, "survivors": items}
        report.data = json.dumps(payload)
        self.report.publish(report)
        if self.log_path and report.data != self.last_saved:
            tmp = self.log_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(self.log_path)
            self.last_saved = report.data


def main():
    rclpy.init()
    node = Tracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
