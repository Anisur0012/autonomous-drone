import json
import math
import sys
import time
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from nav_msgs.msg import Odometry, OccupancyGrid, Path as RosPath
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from explore_lite_msgs.msg import ExploreStatus
from lifecycle_msgs.srv import GetState
from tf2_ros import Buffer, TransformListener, TransformException
from rclpy.time import Time


class Benchmark(Node):
    def __init__(self, target):
        super().__init__("trial_benchmark")
        self.target = Path(target)
        self.start = None
        self.finish = None
        self.home = None
        self.last = None
        self.distance = 0.0
        self.repeat = 0.0
        self.cells = set()
        self.last_cell = None
        self.status = "waiting"
        self.mission = None
        self.map_stats = {}
        self.wall_start = time.monotonic()
        self.trail = RosPath()
        self.trail.header.frame_id = "map"
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(RosPath, "/trial/travel_path", qos)
        self.create_subscription(Odometry, "/odom", self.odom, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, qos)
        self.create_subscription(ExploreStatus, "/explore/status", self.on_status, qos)
        self.create_subscription(String, "/mission/status", self.on_mission, qos)
        self.create_timer(2.0, self.save)

    def odom(self, m):
        p = m.pose.pose.position
        now = (p.x, p.y)
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.home is None:
            self.home = now
        self.stamp = stamp
        self.position = now
        if self.start is None and math.dist(now, self.home) > 0.10:
            self.start = stamp
        if self.start is None or self.finish is not None:
            return
        if self.last is None or math.dist(self.last, now) >= 0.05:
            cell = (math.floor(p.x / 0.5), math.floor(p.y / 0.5))
            if self.last is not None:
                step = math.dist(self.last, now)
                if step < 0.5:
                    self.distance += step
                    if cell in self.cells and cell != self.last_cell:
                        self.repeat += 1
            self.cells.add(cell)
            self.last = now
            self.last_cell = cell
            try:
                t = self.buffer.lookup_transform("map", "base_link", Time()).transform
            except TransformException:
                return
            q = PoseStamped()
            q.header.frame_id = "map"
            q.header.stamp = m.header.stamp
            q.pose.orientation = t.rotation
            q.pose.position.x, q.pose.position.y = t.translation.x, t.translation.y
            self.trail.header.stamp = m.header.stamp
            self.trail.poses.append(q)

    def on_map(self, m):
        area = m.info.resolution**2
        self.map_stats = {
            "free_m2": round(m.data.count(0) * area, 2),
            "occupied_m2": round(sum(x >= 65 for x in m.data) * area, 2),
            "unknown_m2_in_map_bounds": round(m.data.count(-1) * area, 2),
        }

    def on_status(self, m):
        self.status = m.status
        if m.status == "returned_to_origin" and self.start is not None:
            self.finish = getattr(self, "stamp", self.start)
        self.save()

    def on_mission(self, m):
        try:
            self.mission = json.loads(m.data)
        except (ValueError, TypeError):
            return
        if self.mission.get("status") == "complete" and self.start is not None:
            self.finish = getattr(self, "stamp", self.start)

    def save(self):
        self.pub.publish(self.trail)
        elapsed = (
            None
            if self.start is None
            else round((self.finish if self.finish is not None else self.stamp) - self.start, 1)
        )
        result = {
            "status": self.status,
            "sim_elapsed_seconds": elapsed,
            "wall_elapsed_since_benchmark_start_s": round(time.monotonic() - self.wall_start, 1),
            "distance_m": round(self.distance, 2),
            "unique_0.5m_odom_cells": len(self.cells),
            "reentered_0.5m_cells_count": int(self.repeat),
            "home_distance_odom_m": round(math.dist(self.position, self.home), 2)
            if self.home
            else None,
            "map": self.map_stats,
            "survivors": self.mission.get("survivors")
            if self.mission
            else "not part of this baseline",
            "mission": self.mission,
        }
        tmp = self.target.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(self.target)


def main():
    target = sys.argv[1]
    rclpy.init(args=sys.argv[2:])
    n = Benchmark(target)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            n.save()
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
