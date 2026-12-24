import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from nav_msgs.msg import OccupancyGrid
from lifecycle_msgs.srv import GetState
from lifecycle_msgs.msg import State


class Ready(Node):
    def __init__(self):
        super().__init__("trial_readiness")
        self.map = False
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.create_subscription(
            OccupancyGrid,
            "/map",
            self.on_map,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.client = self.create_client(GetState, "/bt_navigator/get_state")

    def on_map(self, m):
        self.map = m.info.width > 0 and m.info.height > 0 and 0 in m.data


def main():
    nav = sys.argv[1] == "nav"
    rclpy.init(args=sys.argv[2:])
    n = Ready()
    future = None
    deadline = time.monotonic() + 100
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(n, timeout_sec=0.2)
            if not n.map or not n.buffer.can_transform("map", "base_link", Time()):
                continue
            if not nav:
                return
            if future is None and n.client.service_is_ready():
                future = n.client.call_async(GetState.Request())
            if future is not None and future.done():
                if future.result().current_state.id == State.PRIMARY_STATE_ACTIVE:
                    return
                future = None
                time.sleep(0.3)
        raise RuntimeError(
            "Timed out waiting for " + ("active Nav2" if nav else "SLAM map and pose")
        )
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
