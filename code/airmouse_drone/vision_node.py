import argparse
import os
import json
from pathlib import Path
import struct
import subprocess
import sys
import time
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String


def decode(msg):
    enc = msg.encoding.lower()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if channels is None:
        raise ValueError("Unsupported camera encoding: " + enc)
    data = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
    img = data[:, : msg.width * channels].reshape(msg.height, msg.width, channels)
    if enc in ("rgb8", "rgba8"):
        return np.ascontiguousarray(img[:, :, :3][:, :, ::-1])
    if enc == "mono8":
        return np.repeat(img, 3, axis=2)
    return np.ascontiguousarray(img[:, :, :3])


class VisionNode(Node):
    def __init__(self, args):
        super().__init__("airmouse_survivor_vision")
        self.latest = None
        self.last_stamp = None
        self.result = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.received = 0
        self.processed = 0
        self.last_report = time.monotonic()
        self.last_camera = 0.0
        self.last_result = 0.0
        self.started = time.monotonic()
        self.annotated = self.create_publisher(
            Image,
            "/vision/annotated",
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.detections = self.create_publisher(String, "/vision/detections", 10)
        self.create_subscription(Image, "/camera/image", self.on_frame, qos_profile_sensor_data)
        worker = Path(__file__).with_name("yolo_worker.py")
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("DYLD_", "CONDA_", "PIXI_"))
            and k not in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "VIRTUAL_ENV")
        }
        self.proc = subprocess.Popen(
            [
                args.worker_python,
                str(worker),
                "--weights",
                args.weights,
                "--confidence",
                str(args.confidence),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        ready = self.proc.stdout.readline()
        if not ready:
            raise RuntimeError("YOLO worker did not start; see its log.")
        self.get_logger().info(f"YOLO worker ready: {ready.decode().strip()}")
        self.thread = threading.Thread(target=self.infer_loop, daemon=True)
        self.thread.start()
        self.create_timer(0.1, self.tick)

    def on_frame(self, msg):
        with self.lock:
            self.latest = msg
            self.received += 1
            self.last_camera = time.monotonic()

    def infer_loop(self):
        while not self.stop_event.is_set():
            with self.lock:
                m = self.latest
            if m is None:
                self.stop_event.wait(0.05)
                continue
            stamp = (m.header.stamp.sec, m.header.stamp.nanosec)
            if stamp == self.last_stamp:
                self.stop_event.wait(0.05)
                continue
            self.last_stamp = stamp
            try:
                frame = decode(m)
                self.proc.stdin.write(struct.pack(">II", m.width, m.height) + frame.tobytes())
                self.proc.stdin.flush()
                response = self.proc.stdout.readline()
                if not response:
                    raise RuntimeError("YOLO worker exited")
                boxes = json.loads(response)
                annotated = self.proc.stdout.read(m.width * m.height * 3)
                if len(annotated) != m.width * m.height * 3:
                    raise RuntimeError("Incomplete annotated frame")
                with self.lock:
                    self.result = (m, stamp, boxes, annotated)
                    self.processed += 1
                    self.last_result = time.monotonic()
            except Exception as exc:
                self.get_logger().error(str(exc))
                self.stop_event.wait(0.3)

    def tick(self):
        now = time.monotonic()
        with self.lock:
            result = self.result
            self.result = None
            received, processed = self.received, self.processed
            last_camera, last_result = self.last_camera, self.last_result
        if now - self.last_report >= 5:
            self.get_logger().info(
                f"Camera received={received}; YOLO processed={processed}; camera age={now - (last_camera or self.started):.1f}s; inference age={now - (last_result or self.started):.1f}s"
            )
            self.last_report = now
        if result is None:
            return
        m, stamp, boxes, annotated = result

        data = String()
        data.data = json.dumps(
            {
                "stamp": {"sec": stamp[0], "nanosec": stamp[1]},
                "width": m.width,
                "height": m.height,
                "detections": boxes,
            }
        )
        self.detections.publish(data)
        preview = np.frombuffer(annotated, np.uint8).reshape(m.height, m.width, 3)[::2, ::2, :]
        out = Image()
        out.header = m.header
        out.height = preview.shape[0]
        out.width = preview.shape[1]
        out.encoding = "bgr8"
        out.is_bigendian = 0
        out.step = out.width * 3
        out.data = preview.tobytes()
        self.annotated.publish(out)
        if boxes:
            self.get_logger().info(f"Survivor dummy visible: {len(boxes)} detection(s)")

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=1)
        if self.thread.is_alive():
            self.proc.terminate()
            self.thread.join(timeout=1)
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker-python", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--confidence", type=float, default=0.50)
    args, ros = p.parse_known_args()
    rclpy.init(args=ros)
    node = VisionNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
