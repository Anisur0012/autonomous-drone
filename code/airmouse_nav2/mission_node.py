import json
import math
import os
import time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.time import Time
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from tf2_ros import Buffer, TransformListener, TransformException
from nav2_msgs.action import NavigateToPose, Spin, BackUp, DriveOnHeading
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Bool, Int32, String
from visualization_msgs.msg import MarkerArray
from action_msgs.msg import GoalStatus
from mission_markers import build_markers
from search_planner import Coverage, Leads, next_view, view_gain, approach_view, wrap


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp(s):
    return s.sec + s.nanosec * 1e-9


TARGET = 6
TIME_LIMIT = 2700.0
MAX_PASSES = 3


class Mission(Node):
    def __init__(self):
        super().__init__("airmouse_nav2_mission")
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.nav = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.spin = ActionClient(self, Spin, "/spin")
        self.backup = ActionClient(self, BackUp, "/backup")
        self.ahead = ActionClient(self, DriveOnHeading, "/drive_on_heading")
        self.markers = self.create_publisher(MarkerArray, "/mission/markers", q)
        self.loc = self.create_publisher(Bool, "/mission/localization_ok", q)
        self.status_pub = self.create_publisher(String, "/mission/status", q)
        self.ready_pub = self.create_publisher(Bool, "/mission/ready", q)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, q)
        self.create_subscription(Int32, "/survivors/count", self.on_count, q)
        self.create_subscription(String, "/survivors/report", self.on_report, q)
        self.create_subscription(String, "/survivors/candidates", self.on_candidates, 10)
        self.create_subscription(OccupancyGrid, "/global_costmap/costmap", self.on_grid, q)
        self.create_subscription(Image, "/vision/annotated", self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.home = None
        self.pose = None
        self.clock_start = None
        self.finished = None
        self.count = 0
        self.report = []
        self.mode = "explore"
        self.detail = "Waiting for camera and map"
        self.phase = "waiting"
        self.pending = None
        self.action_handle = None
        self.result = None
        self.canceling = False
        self.coverage = Coverage()
        self.leads = Leads()
        self.lead = None
        self.goal = None
        self.blocked = []
        self.passes = 0
        self.failures = 0
        self.camera_at = -1.0
        self.odom_at = -1.0
        self.scan_at = -1.0
        self.scan = None
        self.grid = None
        self.map = None
        self.stable_since = None
        self.last_pose = None
        self.last_pub = -1.0
        self.hold_until = 0.0
        self.kind = ""
        self.last_check = -1.0
        self.ready_since = None
        self.client = None
        self.rolling = False
        self.count_at_target = 0
        self.deadline = 0.0
        self.return_attempts = 0
        self.last_log = ""
        self.path = Path(os.environ["AIRMOUSE_RUN_LOG"]) / "mission.json"
        self.create_timer(0.15, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_count(self, m):
        self.count = m.data

    def on_report(self, m):
        try:
            self.report = json.loads(m.data)["survivors"]
        except (ValueError, KeyError, TypeError):
            pass

    def on_image(self, m):
        self.camera_at = stamp(m.header.stamp)
        if self.map is None or self.home is None or self.stable_since is None:
            return
        try:
            t = self.buffer.lookup_transform(
                "map", "base_link", Time.from_msg(m.header.stamp)
            ).transform
        except TransformException:
            return
        self.coverage.mark(*self.map, (t.translation.x, t.translation.y, yaw(t.rotation)))

    def on_scan(self, m):
        self.scan_at = stamp(m.header.stamp)
        self.scan = m

    def on_odom(self, m):
        self.odom_at = stamp(m.header.stamp)

    @staticmethod
    def as_grid(m):
        return (
            np.asarray(m.data, dtype=np.int16).reshape(m.info.height, m.info.width),
            (m.info.origin.position.x, m.info.origin.position.y),
            m.info.resolution,
        )

    def on_grid(self, m):
        if m.header.frame_id == "map" and m.info.width and m.info.height:
            self.grid = self.as_grid(m)

    def on_map(self, m):
        if m.info.width and m.info.height:
            self.map = self.as_grid(m)

    def on_candidates(self, m):
        if self.pose is None:
            return
        try:
            self.leads.add(json.loads(m.data), self.now(), self.pose[:2])
        except (ValueError, KeyError, TypeError):
            pass

    def log(self, text):
        self.detail = text
        if text != self.last_log:
            self.last_log = text
            self.get_logger().info(
                f"{text} | pose=({self.pose[0]:.2f},{self.pose[1]:.2f}) found={self.count}"
            )

    def update_pose(self):
        n = self.now()
        try:
            t = self.buffer.lookup_transform("map", "base_link", Time())
            p = t.transform.translation
            q = t.transform.rotation
            pose = (p.x, p.y, yaw(q))
            age = n - stamp(t.header.stamp)
            ok = (
                -0.2 <= age <= 0.55
                and 0 <= n - self.scan_at <= 0.6
                and 0 <= n - self.odom_at <= 0.6
            )
            if self.last_pose and math.dist(pose[:2], self.last_pose[:2]) > 0.32:
                ok = False
            self.last_pose = pose
            if not ok:
                self.stable_since = None
                return False
            if self.stable_since is None:
                self.stable_since = n
            self.pose = pose
            if n - self.stable_since < 0.5:
                return False
            if self.home is None:
                self.home = pose
            return True
        except TransformException:
            self.stable_since = None
            return False

    def send(self, client, goal, kind, timeout):
        if self.pending is not None or not client.server_is_ready():
            return False
        if self.action_handle is not None:
            if not (self.rolling and client is self.nav and self.client is self.nav):
                return False
            self.action_handle = None
        self.client = client
        self.rolling = False
        self.pending = client.send_goal_async(goal)
        self.result = None
        self.kind = kind
        self.deadline = self.now() + timeout
        self.canceling = False
        return True

    def navigate(self, pose, kind):
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.header.stamp = self.get_clock().now().to_msg()
        g.pose.pose.position.x, g.pose.pose.position.y, h = map(float, pose)
        g.pose.pose.orientation.z = math.sin(h / 2)
        g.pose.pose.orientation.w = math.cos(h / 2)
        return self.send(self.nav, g, kind, 150.0)

    def turn(self, heading, kind):
        g = Spin.Goal()
        g.target_yaw = wrap(heading - self.pose[2])
        g.time_allowance.sec = 20
        return self.send(self.spin, g, kind, 25.0)

    def go(self, view, kind):
        if math.dist(view[:2], self.pose[:2]) < 0.22:
            return self.turn(view[2], kind)
        return self.navigate(view, kind)

    def clearance(self, forward):
        r = np.asarray(self.scan.ranges, float)
        a = self.scan.angle_min + np.arange(len(r)) * self.scan.angle_increment
        ok = np.isfinite(r) & (r > 0.05)
        x = r[ok] * np.cos(a[ok]) * (1 if forward else -1)
        y = r[ok] * np.sin(a[ok])
        hit = x[(np.abs(y) < 0.33) & (x > 0.2)]
        return float(hit.min()) - 0.31 if len(hit) else 5.0

    def escape(self):
        front, rear = self.clearance(True), self.clearance(False)
        forward = front >= rear
        d = min(0.35, max(front, rear) - 0.08)
        if d < 0.08:
            return False
        g = (DriveOnHeading if forward else BackUp).Goal()
        g.target.x = float(d)
        g.speed = 0.10
        g.time_allowance.sec = 10
        self.log(f"Making room: {'forward' if forward else 'back'} {d:.2f} m")
        return self.send(self.ahead if forward else self.backup, g, "escape", 14.0)

    def poll(self):
        if self.pending is not None and self.pending.done():
            try:
                self.action_handle = self.pending.result()
            except Exception:
                self.action_handle = None
            self.pending = None
            if self.action_handle is None or not self.action_handle.accepted:
                self.action_handle = None
                return False
            if self.canceling:
                self.action_handle.cancel_goal_async()
            self.result = self.action_handle.get_result_async()
        if self.action_handle is not None and self.result.done():
            try:
                ok = self.result.result().status == GoalStatus.STATUS_SUCCEEDED
            except Exception:
                ok = False
            self.action_handle = None
            self.result = None
            return ok
        if self.action_handle is not None and self.now() > self.deadline and not self.canceling:
            self.action_handle.cancel_goal_async()
            self.canceling = True
        return None

    def abort(self):
        if self.canceling:
            return
        self.canceling = True
        if self.action_handle is not None:
            self.action_handle.cancel_goal_async()

    def blocked_now(self):
        n = self.now()
        self.blocked = [b for b in self.blocked if b[2] > n]
        return self.blocked

    def elapsed(self):
        return 0.0 if self.clock_start is None else self.now() - self.clock_start

    def choose(self):
        now = self.now()
        self.goal = None
        self.lead = None
        if self.count >= TARGET or self.passes >= MAX_PASSES or self.elapsed() > TIME_LIMIT:
            self.mode = "return"
            self.log("Returning to recorded home")
            if self.navigate(self.home, "home"):
                self.phase = "action"
                self.return_attempts += 1
            return
        if self.failures >= 2 and self.scan is not None:
            self.failures = 0
            if self.escape():
                self.phase = "action"
                return
        lead = self.leads.best(now, self.pose[:2], self.report)
        if lead is not None:
            v = approach_view(
                *self.map, *self.grid, self.pose[:2], lead["at"], lead.setdefault("views", [])
            )
            if v is None:
                self.leads.failed(lead, now, False)
            elif self.go(v, "candidate"):
                self.lead = lead
                self.goal = v
                self.count_at_target = self.count
                self.phase = "action"
                self.log(
                    f"Approaching possible survivor near ({lead['at'][0]:.1f}, {lead['at'][1]:.1f})"
                )
            return

        view = 3.2 if self.passes == 0 else 2.2
        v = next_view(*self.map, *self.grid, self.pose, self.coverage, self.blocked_now(), view)
        if v is None:
            if self.blocked:
                self.blocked = []
                self.log("Retrying postponed viewpoints")
                self.passes += 0.25
                return
            self.passes = math.floor(self.passes) + 1
            self.coverage.reset()
            self.log(f"Search pass {self.passes} finished; {TARGET - self.count} survivors missing")
            return
        if self.go(v[:3], "view"):
            self.goal = v
            self.phase = "action"
            self.last_check = now
            self.log(f"Inspecting ({v[0]:.1f}, {v[1]:.1f}): {v[3]:.1f} m2 unseen")

    def tick(self):
        n = self.now()
        ok = self.update_pose()
        self.loc.publish(Bool(data=ok))
        ready = (
            ok
            and 0 <= n - self.camera_at < 3.0
            and self.grid is not None
            and self.nav.server_is_ready()
        )
        self.ready_pub.publish(Bool(data=ready))
        if self.home is None:
            return
        if (
            self.clock_start is None
            and self.pose
            and math.dist(self.pose[:2], self.home[:2]) > 0.10
        ):
            self.clock_start = n
        self.publish()
        if not ok or self.phase == "terminal":
            return
        if self.phase == "waiting":
            if not ready or self.map is None:
                self.ready_since = None
                return
            if self.ready_since is None:
                self.ready_since = n
            if n - self.ready_since < 2.0:
                return
            self.mode = "search"
            self.phase = "choose"
        if self.phase == "choose":
            self.choose()
        elif self.phase == "action":
            outcome = self.poll()
            if outcome is None:
                if self.canceling:
                    return
                if self.kind in ("view", "candidate") and self.count >= TARGET:
                    self.abort()
                elif self.kind == "candidate" and self.count > self.count_at_target:
                    self.abort()
                elif self.kind == "view" and n - self.last_check > 1.5:
                    self.last_check = n
                    if self.leads.best(n, self.pose[:2], self.report) is not None:
                        self.abort()
                    else:
                        gain, _ = view_gain(
                            *self.map, self.coverage, [self.goal[0]], [self.goal[1]]
                        )
                        if gain.max() < max(0.25, 0.3 * self.goal[3]):
                            self.rolling = True
                            self.phase = "choose"
                            self.choose()
                            if self.rolling:
                                self.rolling = False
                                self.phase = "action"
                                self.kind = "view"
                                self.goal = (*self.pose[:2], 0.0, 1e9)
                                self.abort()
                return
            interrupted = self.canceling and n <= self.deadline
            self.phase = "choose"
            if self.kind == "home":
                near = math.dist(self.pose[:2], self.home[:2]) <= 0.35
                if near and self.count >= TARGET:
                    self.finished = n
                    self.mode = "complete"
                    self.phase = "terminal"
                    self.log("All survivors confirmed; home reached")
                elif near or self.return_attempts >= 6:
                    self.finished = n
                    self.mode = "incomplete"
                    self.phase = "terminal"
                    self.log(
                        f"Home; {TARGET - self.count} survivors not found"
                        if near
                        else "Could not confirm return home"
                    )
                elif not outcome:
                    self.failures += 1
                if self.phase == "choose" and self.failures >= 2 and self.scan is not None:
                    self.failures = 0
                    if self.escape():
                        self.phase = "action"
            elif self.kind == "candidate":
                if self.count > self.count_at_target:
                    self.failures = 0
                else:
                    self.lead["views"].append(self.goal)
                    if outcome:
                        self.failures = 0
                        self.phase = "confirm"
                        self.hold_until = n + 4.0
                        self.log("Confirming survivor")
                    else:
                        self.failures += 1
                        self.leads.failed(self.lead, n, False)
            elif self.kind == "view":
                if outcome:
                    self.failures = 0

                    gain, _ = view_gain(*self.map, self.coverage, [self.goal[0]], [self.goal[1]])
                    if gain.max() > 0.8 * self.goal[3]:
                        self.blocked.append((*self.goal[:2], n + 60.0))
                elif not interrupted:
                    self.failures += 1
                    self.blocked.append((*self.goal[:2], n + 60.0))
        elif self.phase == "confirm":
            if self.count > self.count_at_target:
                self.phase = "choose"
            elif n >= self.hold_until:
                self.leads.failed(self.lead, n, True)
                self.phase = "choose"

    def publish(self):
        n = self.now()
        if n - self.last_pub < 0.5:
            return
        self.last_pub = n
        elapsed = (
            0.0
            if self.clock_start is None
            else max(0.0, (self.finished if self.finished is not None else n) - self.clock_start)
        )
        self.markers.publish(
            build_markers(
                self.home[:2],
                self.count,
                6,
                self.mode,
                self.get_clock().now().to_msg(),
                self.detail,
                elapsed,
                self.finished is not None,
            )
        )
        payload = {
            "status": self.mode,
            "phase": self.phase,
            "survivors": self.count,
            "goal": 6,
            "elapsed_sim_seconds": round(elapsed, 2),
            "home": self.home[:2],
            "home_distance_m": round(math.dist(self.pose[:2], self.home[:2]), 3),
            "detail": self.detail,
            "detections": self.report,
        }
        self.status_pub.publish(String(data=json.dumps(payload)))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.path)


def main():
    rclpy.init()
    node = Mission()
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
