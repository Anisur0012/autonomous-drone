import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry


class ClockGuard(Node):
    def __init__(self):
        super().__init__("airmouse_clock_guard")
        self.last = {}
        self.samples = {}
        self.jump = None
        for topic, kind in (("/clock", Clock), ("/scan", LaserScan), ("/odom", Odometry)):
            self.create_subscription(kind, topic, self.callback(topic), qos_profile_sensor_data)

    def callback(self, topic):
        def receive(msg):
            stamp = msg.clock if topic == "/clock" else msg.header.stamp
            ns = stamp.sec * 1000000000 + stamp.nanosec
            if topic in self.last and ns < self.last[topic]:
                if topic == "/clock" or self.last[topic] - ns > 100000000:
                    self.jump = topic
            self.last[topic] = max(ns, self.last.get(topic, ns))
            self.samples[topic] = self.samples.get(topic, 0) + 1

        return receive


def main():
    rclpy.init()
    node = ClockGuard()
    topics = ("/clock", "/scan", "/odom")
    stable = None
    next_report = time.monotonic() + 5
    deadline = time.monotonic() + 75
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            counts = {t: node.count_publishers(t) for t in topics}
            if time.monotonic() >= next_report:
                print(f"Waiting: publishers={counts}, samples={node.samples}", flush=True)
                next_report = time.monotonic() + 5
            if node.jump:
                raise RuntimeError(
                    f"Backward simulation timestamp on {node.jump}; close other simulator launches or select another ROS domain."
                )
            if any(n > 1 for n in counts.values()):
                raise RuntimeError(
                    f"Multiple ROS publishers detected: {counts}. Close other launches or choose another ROS domain."
                )
            if all(n == 1 for n in counts.values()) and all(
                node.samples.get(t, 0) > 2 for t in topics
            ):
                if stable is None:
                    stable = time.monotonic()
                if time.monotonic() - stable >= 2:
                    print(f"Clock, scan and odometry verified: {counts}", flush=True)
                    return
            else:
                stable = None
        raise RuntimeError(
            f"Simulation streams not ready: publishers={counts}, samples={node.samples}"
        )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
