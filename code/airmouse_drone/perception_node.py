import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import Imu, LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from localization import MotionFilter, wrap, GridMap, HeightFilter, LidarOdometry, level_scan
from drone_config import *


def sec(s):
    return s.sec + s.nanosec * 1e-9


class Perception(Node):
    def __init__(self):
        super().__init__("drone_perception")
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.odo = LidarOdometry()
        self.hf = HeightFilter()
        self.gm = GridMap()
        self.mf = MotionFilter()
        self.good = -9.0
        self.k = 0
        self.rate = 0.0
        self.roll = self.pitch = 0.0
        self.turn = 0.0
        self.used = 0.0
        self.imu_t = None
        self.z = REST_Z
        self.vz = 0.0
        self.zt = None
        self.n = 0
        self.scan_pub = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", q)
        self.tf = TransformBroadcaster(self)
        self.fixed = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.frame_id = "map"
        t.child_frame_id = "odom"
        t.transform.rotation.w = 1.0
        self.fixed.sendTransform(t)
        self.create_subscription(Imu, "/imu", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/height_raw", self.on_height, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan_raw", self.on_scan, qos_profile_sensor_data)
        self.create_timer(1.0, self.publish_map)

    def on_imu(self, m):
        t = sec(m.header.stamp)
        o = m.orientation
        self.roll = math.atan2(2 * (o.w * o.x + o.y * o.z), 1 - 2 * (o.x * o.x + o.y * o.y))
        self.pitch = math.asin(max(-1, min(1, 2 * (o.w * o.y - o.z * o.x))))
        if self.imu_t is not None and 0 < t - self.imu_t < 0.2:
            g = m.angular_velocity
            r = (g.y * math.sin(self.roll) + g.z * math.cos(self.roll)) / max(
                0.5, math.cos(self.pitch)
            )
            self.turn += (t - self.imu_t) * r
            self.rate += 0.2 * (r - self.rate)
        self.imu_t = t
        if self.good < 0:
            return

        a = m.linear_acceleration
        h = wrap(self.odo.pose[2] + self.turn - self.used)
        cr, sr, cp, sp = (
            math.cos(self.roll),
            math.sin(self.roll),
            math.cos(self.pitch),
            math.sin(self.pitch),
        )
        fx = cp * a.x + sp * (sr * a.y + cr * a.z)
        fy = cr * a.y - sr * a.z
        self.mf.predict(
            t, (math.cos(h) * fx - math.sin(h) * fy, math.sin(h) * fx + math.cos(h) * fy)
        )
        self.k += 1
        if self.k % 3 == 0 and t - self.good < 0.4:
            self.publish_pose(m.header.stamp, h)

    def on_height(self, m):
        r = [v for v in m.ranges if math.isfinite(v)]
        if not r:
            return
        t = sec(m.header.stamp)
        old = self.z
        self.z = self.hf.update(t, float(np.median(r)), self.roll, self.pitch, self.vz) or self.z
        if self.zt is not None and t > self.zt:
            self.vz = float(
                np.clip(0.8 * self.vz + 0.2 * (self.z - old) / (t - self.zt), -0.6, 0.6)
            )
        self.zt = t

    def on_scan(self, m):
        t = sec(m.header.stamp)
        a = m.angle_min + np.arange(len(m.ranges)) * m.angle_increment
        if self.zt is None or self.imu_t is None:
            return
        p = level_scan(m.ranges, a, self.roll, self.pitch, self.z)
        turn = self.turn - self.used
        self.used = self.turn
        k = np.round((np.arctan2(p[:, 1], p[:, 0]) - m.angle_min) / m.angle_increment).astype(
            int
        ) % len(a)
        r = np.full(len(a), np.inf)
        np.minimum.at(r, k, np.hypot(*p.T))
        s = LaserScan()
        s.header.stamp = m.header.stamp
        s.header.frame_id = "base_link"
        s.angle_min, s.angle_max, s.angle_increment = m.angle_min, m.angle_max, m.angle_increment
        s.range_min, s.range_max = m.range_min, m.range_max
        s.scan_time = 0.1
        s.ranges = r.astype(np.float32).tolist()
        self.scan_pub.publish(s)
        if not self.odo.update(t, p, turn):
            if self.odo.lost % 10 == 1:
                self.get_logger().warn(
                    f"Lidar match weak ({self.odo.quality:.2f}, {len(p)} points)"
                )
            return
        self.good = t
        self.mf.correct(t, self.odo.pose[:2])
        self.n += 1
        if self.n < 20 or self.n % 3 == 0:
            self.gm.add(self.odo.pose, p)

    def publish_pose(self, stamp, h):
        x, y = map(float, self.mf.p)
        f = TransformStamped()
        f.header.stamp = stamp
        f.header.frame_id = "odom"
        f.child_frame_id = "base_link"
        f.transform.translation.x, f.transform.translation.y, f.transform.translation.z = (
            x,
            y,
            float(self.z),
        )
        f.transform.rotation.z, f.transform.rotation.w = math.sin(h / 2), math.cos(h / 2)
        self.tf.sendTransform(f)
        o = Odometry()
        o.header = f.header
        o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = x, y, float(self.z)
        o.pose.pose.orientation = f.transform.rotation
        v = self.mf.v
        o.twist.twist.linear.x = float(math.hypot(*v))
        o.twist.twist.linear.z = self.vz
        o.twist.twist.angular.z = float(self.rate)
        o.twist.covariance[0] = float(v[0])
        o.twist.covariance[1] = float(v[1])
        self.odom_pub.publish(o)

    def publish_map(self):
        if not self.n:
            return
        g, o, r = self.gm.grid()
        m = OccupancyGrid()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.info.resolution = r
        m.info.height, m.info.width = g.shape
        m.info.origin.position.x, m.info.origin.position.y = map(float, o)
        m.info.origin.orientation.w = 1.0
        m.data = g.astype(np.int8).ravel().tolist()
        self.map_pub.publish(m)


def spin(cls):
    rclpy.init()
    n = cls()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    spin(Perception)
