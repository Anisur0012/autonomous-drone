import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster


class Relay(Node):
    def __init__(self):
        super().__init__("trial_tf_relay")
        self.dynamic = TransformBroadcaster(self)
        self.static = StaticTransformBroadcaster(self)
        self.frames = set()
        self.create_subscription(Odometry, "/odom", self.odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.scan, qos_profile_sensor_data)

    def odom(self, msg):
        t = TransformStamped()
        t.header = msg.header
        t.child_frame_id = "base_link"
        p = msg.pose.pose.position
        t.transform.translation.x = p.x
        t.transform.translation.y = p.y
        t.transform.translation.z = p.z
        t.transform.rotation = msg.pose.pose.orientation
        self.dynamic.sendTransform(t)

    def scan(self, msg):
        frame = msg.header.frame_id
        if not frame or frame in self.frames or frame == "base_link":
            return
        t = TransformStamped()
        t.header.stamp = msg.header.stamp
        t.header.frame_id = "base_link"
        t.child_frame_id = frame
        t.transform.translation.z = 0.212
        t.transform.rotation.w = 1.0
        self.static.sendTransform(t)
        self.frames.add(frame)


def main():
    rclpy.init()
    n = Relay()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
