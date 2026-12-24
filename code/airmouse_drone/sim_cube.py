import math
import numpy as np
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import BatteryState
from std_msgs.msg import Bool
from perception_node import spin


class Cube(Node):
    def __init__(self):
        super().__init__("sim_cube")
        self.rng = np.random.default_rng()
        self.bias = np.zeros(2)
        self.sp = Twist()
        self.at = -9
        self.arm = False
        self.used = 0.0
        self.last = None
        self.out = self.create_publisher(Twist, "/drone/cmd_vel", 10)
        self.en = self.create_publisher(Bool, "/drone/enable", 10)
        self.bat = self.create_publisher(BatteryState, "/battery", 10)
        self.create_subscription(Twist, "/drone/setpoint", self.on_sp, 10)
        self.create_subscription(Bool, "/drone/arm", lambda m: setattr(self, "arm", m.data), 10)
        self.create_timer(0.05, self.tick)

    def on_sp(self, m):
        self.sp = m
        self.at = self.get_clock().now().nanoseconds * 1e-9

    def tick(self):
        n = self.get_clock().now().nanoseconds * 1e-9
        dt = 0.05 if self.last is None else min(0.2, n - self.last)
        self.last = n
        self.bias += -self.bias * dt / 8 + self.rng.normal(0, 0.08 * math.sqrt(max(0, dt) / 4), 2)
        m = Twist()
        s = self.sp
        if self.arm and n - self.at < 0.5:
            m.linear.x, m.linear.y, m.linear.z, m.angular.z = (
                s.linear.x + float(self.bias[0]),
                s.linear.y + float(self.bias[1]),
                s.linear.z,
                s.angular.z,
            )
        self.en.publish(Bool(data=self.arm))
        self.out.publish(m)
        self.used += (325.0 if self.arm else 35.0) * dt / 3600
        b = BatteryState()
        b.percentage = max(0.0, 1 - self.used / (11.1 * 10 * 0.8))
        b.present = True
        self.bat.publish(b)


if __name__ == "__main__":
    spin(Cube)
