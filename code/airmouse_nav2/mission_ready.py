import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import Bool


def main():
    rclpy.init()
    n = Node("mission_ready_check")
    ready = [False]
    n.create_subscription(
        Bool,
        "/mission/ready",
        lambda m: ready.__setitem__(0, m.data),
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    end = time.monotonic() + 100
    try:
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.2)
            if ready[0]:
                return
        raise RuntimeError("Mission not ready: check camera/YOLO, mission and costmap logs")
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
