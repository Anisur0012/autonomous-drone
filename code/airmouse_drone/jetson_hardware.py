import argparse
import math
import struct
import threading
import time
import numpy as np
from drone_config import *

GUIDED, LAND = 4, 9
VELOCITY_ONLY = 0b0000010111000111


def imu_to_ros(roll, pitch, rates, accel_mg):
    r, p = roll / 2, -pitch / 2
    quat = (
        math.cos(r) * math.cos(p),
        math.sin(r) * math.cos(p),
        math.cos(r) * math.sin(p),
        -math.sin(r) * math.sin(p),
    )
    flip = np.array([1.0, -1.0, -1.0])
    return quat, np.array(rates) * flip, np.array(accel_mg) * 9.80665e-3 * flip


def velocity_to_cube(x, y, z, yaw_rate):
    return x, -y, -z, -yaw_rate


def pose_to_cube(x, y, z, yaw):
    return x, -y, -z, -yaw


def read_tfmini(buffer):
    out = []
    while len(buffer) >= 9:
        if buffer[:2] != b"YY":
            del buffer[0]
            continue
        if sum(buffer[:8]) & 0xFF != buffer[8]:
            del buffer[0]
            continue
        cm, strength = struct.unpack("<HH", buffer[2:6])
        if 100 <= strength < 65535 and 5 <= cm <= 800:
            out.append(cm / 100)
        del buffer[:9]
    return out


def turn_scan(ranges, angle_min, step, yaw):
    r = np.asarray(ranges, float)
    a = angle_min + np.arange(len(r)) * step + yaw
    n = max(1, round(2 * math.pi / abs(step)))
    k = np.floor((a + math.pi) / (2 * math.pi) * n + 0.5).astype(int) % n
    out = np.full(n, np.inf)
    ok = np.isfinite(r) & (r > 0.05)
    np.minimum.at(out, k[ok], r[ok])
    return out, 2 * math.pi / n


def match_camera(frame, hfov):
    import cv2

    scale = (IMAGE_W / math.tan(CAMERA_HFOV / 2)) / (frame.shape[1] / math.tan(hfov / 2))
    f = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    y, x = max(0, (f.shape[0] - IMAGE_H) // 2), max(0, (f.shape[1] - IMAGE_W) // 2)
    f = f[y : y + IMAGE_H, x : x + IMAGE_W]
    out = np.zeros((IMAGE_H, IMAGE_W, 3), np.uint8)
    y, x = (IMAGE_H - f.shape[0]) // 2, (IMAGE_W - f.shape[1]) // 2
    out[y : y + f.shape[0], x : x + f.shape[1]] = f
    return out


class FlightGate:
    def __init__(self, fly):
        self.fly = fly
        self.active = False
        self.closed = False
        self.t0 = 0.0
        self.lifted = False
        self.reason = ""

    def ready(self, linked, armed, mode, battery):
        return bool(
            self.fly
            and not self.closed
            and linked
            and armed
            and mode == GUIDED
            and battery is not None
        )

    def close(self, reason):
        self.active = False
        self.closed = True
        self.reason = reason

    def step(self, t, want, armed, mode, age, z):
        if not self.fly or self.closed:
            return None
        if not self.active:
            if want and armed and mode == GUIDED:
                self.active = True
                self.t0 = t
                return "takeoff"
            return None
        if mode != GUIDED or not armed:
            self.close("Pilot took over")
            return None
        if not want:
            self.close("Autopilot finished")
            return "land"
        if age > 2.0:
            self.close("Autopilot stopped answering")
            return "land"
        self.lifted = self.lifted or z > CRUISE_Z - 0.12
        if not self.lifted:
            if t - self.t0 > 6.0:
                self.close("Did not lift off")
                return "land"
            return None
        return "hold" if age > 0.5 else "velocity"


def cube(a, ros):
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import BatteryState, Imu
    from std_msgs.msg import Bool
    from pymavlink import mavutil

    M = mavutil.mavlink

    class Cube(Node):
        def __init__(self):
            super().__init__("cube_bridge")
            self.link = mavutil.mavlink_connection(
                a.cube, baud=a.cube_baud, source_system=1, source_component=191
            )
            self.gate = FlightGate(a.fly)
            self.beat = self.asked = self.sp_t = self.vis_t = -9.0
            self.armed = False
            self.mode = None
            self.battery = None
            self.accel = None
            self.sp = Twist()
            self.want = False
            self.z = REST_Z
            self.origin = False
            self.said = ""
            self.imu = self.create_publisher(Imu, "/imu", qos_profile_sensor_data)
            self.bat = self.create_publisher(BatteryState, "/battery", 10)
            self.ready = self.create_publisher(Bool, "/drone/ready", 10)
            self.abort = self.create_publisher(Bool, "/mission/abort", 10)
            self.create_subscription(Twist, "/drone/setpoint", self.on_sp, 10)
            self.create_subscription(Bool, "/drone/arm", self.on_want, 10)
            self.create_subscription(Odometry, "/odom", self.on_odom, 10)
            self.create_timer(0.004, self.read)
            self.create_timer(0.05, self.drive)
            self.create_timer(1.0, self.slow)

        def on_sp(self, m):
            self.sp = m
            self.sp_t = time.monotonic()

        def on_want(self, m):
            self.want = m.data

        def on_odom(self, m):
            t = time.monotonic()
            p = m.pose.pose.position
            self.z = p.z
            if t - self.vis_t < 0.045 or t - self.beat > 3:
                return
            self.vis_t = t
            q = m.pose.pose.orientation
            us = m.header.stamp.sec * 1000000 + m.header.stamp.nanosec // 1000
            x, y, z, h = pose_to_cube(p.x, p.y, p.z, 2 * math.atan2(q.z, q.w))
            if not self.origin:
                self.link.mav.set_gps_global_origin_send(
                    self.link.target_system, 10000000, 10000000, 0
                )
                self.origin = True
            h = math.atan2(math.sin(h), math.cos(h))
            self.link.mav.vision_position_estimate_send(us, x, y, z, 0, 0, h)
            v = m.twist
            self.link.mav.vision_speed_estimate_send(
                us, v.covariance[0], -v.covariance[1], -v.twist.linear.z
            )

        def read(self):
            for _ in range(50):
                m = self.link.recv_match(blocking=False)
                if m is None:
                    return
                if m.get_srcComponent() != 1:
                    continue
                k = m.get_type()
                if k == "HEARTBEAT":
                    self.beat = time.monotonic()
                    self.link.target_system = m.get_srcSystem()
                    self.link.target_component = 1
                    self.mode = m.custom_mode
                    self.armed = bool(m.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
                elif k == "RAW_IMU":
                    self.accel = (m.xacc, m.yacc, m.zacc)
                elif k == "SYS_STATUS":
                    self.battery = m.battery_remaining / 100 if m.battery_remaining >= 0 else None
                elif k == "COMMAND_ACK" and m.result != M.MAV_RESULT_ACCEPTED:
                    self.get_logger().warn(f"Cube refused command {m.command}: {m.result}")
                elif k == "STATUSTEXT":
                    self.get_logger().info("Cube: " + m.text)
                elif k == "ATTITUDE" and self.accel is not None:
                    q, w, f = imu_to_ros(
                        m.roll, m.pitch, (m.rollspeed, m.pitchspeed, m.yawspeed), self.accel
                    )
                    i = Imu()
                    i.header.stamp = self.get_clock().now().to_msg()
                    i.header.frame_id = "base_link"
                    o = i.orientation
                    o.w, o.x, o.y, o.z = q
                    g = i.angular_velocity
                    g.x, g.y, g.z = map(float, w)
                    c = i.linear_acceleration
                    c.x, c.y, c.z = map(float, f)
                    self.imu.publish(i)

        def command(self, n, *p):
            self.link.mav.command_long_send(
                self.link.target_system, 1, n, 0, *(list(p) + [0] * (7 - len(p)))
            )

        def drive(self):
            t = time.monotonic()
            todo = self.gate.step(t, self.want, self.armed, self.mode, t - self.sp_t, self.z)
            if todo == "takeoff":
                self.command(M.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, CRUISE_Z - REST_Z)
            elif todo == "land":
                self.command(M.MAV_CMD_DO_SET_MODE, M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, LAND)
            elif todo in ("velocity", "hold"):
                s = self.sp if todo == "velocity" else Twist()
                x, y, z, w = velocity_to_cube(s.linear.x, s.linear.y, s.linear.z, s.angular.z)
                self.link.mav.set_position_target_local_ned_send(
                    0,
                    self.link.target_system,
                    1,
                    M.MAV_FRAME_BODY_NED,
                    VELOCITY_ONLY,
                    0,
                    0,
                    0,
                    x,
                    y,
                    z,
                    0,
                    0,
                    0,
                    0,
                    w,
                )

        def slow(self):
            t = time.monotonic()
            linked = t - self.beat < 2.5
            self.link.mav.heartbeat_send(
                M.MAV_TYPE_ONBOARD_CONTROLLER, M.MAV_AUTOPILOT_INVALID, 0, 0, 0
            )
            if linked and t - self.asked > 10:
                self.asked = t
                for i, us in (
                    (M.MAVLINK_MSG_ID_ATTITUDE, 10000),
                    (M.MAVLINK_MSG_ID_RAW_IMU, 10000),
                    (M.MAVLINK_MSG_ID_SYS_STATUS, 500000),
                ):
                    self.command(M.MAV_CMD_SET_MESSAGE_INTERVAL, i, us)
            ok = self.gate.ready(linked, self.armed, self.mode, self.battery)
            self.ready.publish(Bool(data=ok))
            if self.gate.closed:
                self.abort.publish(Bool(data=True))
            if self.battery is not None:
                b = BatteryState()
                b.percentage = float(self.battery)
                b.present = True
                self.bat.publish(b)
            text = (
                self.gate.reason
                if self.gate.closed
                else "No Cube heartbeat"
                if not linked
                else "Battery monitor not set up"
                if self.battery is None
                else "Bench mode: movement commands are off"
                if not a.fly
                else "Flying"
                if self.gate.active
                else "Ready"
                if ok
                else "Waiting for pilot: arm and select GUIDED"
            )
            if text != self.said:
                self.said = text
                self.get_logger().info(text)

    run(Cube, ros)


def height(a, ros):
    import serial
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    class Height(Node):
        def __init__(self):
            super().__init__("tfmini")
            self.port = serial.Serial(a.tfmini, 115200, timeout=0)
            self.buffer = bytearray()
            self.pub = self.create_publisher(LaserScan, "/height_raw", qos_profile_sensor_data)
            self.create_timer(0.02, self.tick)

        def tick(self):
            self.buffer += self.port.read(512)
            d = read_tfmini(self.buffer)
            if d:
                m = LaserScan()
                m.header.stamp = self.get_clock().now().to_msg()
                m.header.frame_id = "base_link"
                m.range_min, m.range_max = 0.05, 8.0
                m.ranges = [float(np.median(d))]
                self.pub.publish(m)

    run(Height, ros)


def lidar(a, ros):
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    class Lidar(Node):
        def __init__(self):
            super().__init__("lidar_mount")
            self.pub = self.create_publisher(LaserScan, "/scan_raw", qos_profile_sensor_data)
            self.create_subscription(LaserScan, "/scan_c1", self.on_scan, qos_profile_sensor_data)

        def on_scan(self, m):
            r, step = turn_scan(m.ranges, m.angle_min, m.angle_increment, math.radians(a.lidar_yaw))
            o = LaserScan()
            o.header.stamp = m.header.stamp
            o.header.frame_id = "base_link"
            o.angle_min, o.angle_max, o.angle_increment = -math.pi, math.pi - step, step
            o.range_min, o.range_max, o.scan_time = 0.05, 12.0, m.scan_time
            o.ranges = r.astype(np.float32).tolist()
            self.pub.publish(o)

    run(Lidar, ros)


def camera(a, ros):
    import cv2
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    class Camera(Node):
        def __init__(self):
            super().__init__("camera")
            self.pub = self.create_publisher(Image, "/camera/image", qos_profile_sensor_data)
            self.cap = cv2.VideoCapture(int(a.camera) if a.camera.isdigit() else a.camera)
            if not self.cap.isOpened():
                raise RuntimeError(f"Camera {a.camera} did not open")
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.last = None
            self.sent = None
            self.lock = threading.Lock()
            threading.Thread(target=self.grab, daemon=True).start()
            self.create_timer(0.1, self.tick)

        def grab(self):
            while True:
                ok, f = self.cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                with self.lock:
                    self.last = (self.get_clock().now().to_msg(), f)

        def tick(self):
            with self.lock:
                last = self.last
            if last is None or last is self.sent:
                return
            self.sent = last
            f = match_camera(last[1], math.radians(a.camera_fov))
            m = Image()
            m.header.stamp = last[0]
            m.header.frame_id = "camera"
            m.height, m.width, m.encoding, m.step = IMAGE_H, IMAGE_W, "bgr8", IMAGE_W * 3
            m.data = f.tobytes()
            self.pub.publish(m)

    run(Camera, ros)


def run(cls, ros):
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=ros)
    n = cls()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def options(p):
    p.add_argument("--cube", default="/dev/ttyACM0", help="Cube Orange port")
    p.add_argument("--cube-baud", type=int, default=921600)
    p.add_argument("--lidar", default="/dev/ttyUSB0", help="RPLIDAR C1 port")
    p.add_argument("--lidar-yaw", type=float, default=0.0, help="Lidar mounting angle, degrees")
    p.add_argument("--tfmini", default="/dev/ttyUSB1", help="TF mini port")
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--camera-fov", type=float, default=69.0, help="Camera width angle, degrees")
    p.add_argument("--fly", action="store_true", help="Allow takeoff and movement commands")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("cube", "height", "lidar", "camera"))
    options(p)
    a, ros = p.parse_known_args()
    dict(cube=cube, height=height, lidar=lidar, camera=camera)[a.part](a, ros)
