import argparse
import base64
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import cv2
import numpy as np
from rescue_paths import grid_box, plan_rescue

PAGE = Path(__file__).with_name("dashboard.html")


def map_png(grid):
    g = np.asarray(grid)
    img = np.zeros((*g.shape, 4), np.uint8)
    img[(g >= 0) & (g < 65)] = (247, 244, 240, 255)
    img[g >= 65] = (46, 36, 28, 255)
    return cv2.imencode(".png", img[::-1])[1].tobytes()


class Store:
    def __init__(self, home=(0.625, 0.625)):
        self.lock = threading.Lock()
        self.home = home
        self.grid = None
        self.png = b""
        self.jpg = b""
        self.version = 0
        self.planned = None
        self.state = {
            "status": "waiting",
            "phase": "waiting",
            "detail": "Waiting for robot",
            "elapsed": 0.0,
            "goal": 6,
            "survivors": [],
            "pose": None,
            "trail": [],
            "plan": [],
            "rescue": None,
            "map": None,
            "arena": 15,
            "home_in_arena": home,
            "distance_m": 0.0,
            "height": 0.0,
            "battery": 1.0,
            "touches": None,
        }
        self.abort = False

    def set_map(self, grid, origin, res):
        png = map_png(grid)
        with self.lock:
            self.version += 1
            self.png = png
            self.grid = (np.asarray(grid), origin, res)
            self.state["map"] = {
                "version": self.version,
                "x": origin[0],
                "y": origin[1],
                "w": grid.shape[1] * res,
                "h": grid.shape[0] * res,
            }

    def set_mission(self, m):
        with self.lock:
            self.state.update(
                status=m["status"],
                phase=m["phase"],
                detail=m["detail"],
                elapsed=m["elapsed_sim_seconds"],
                goal=m["goal"],
                height=m.get("height_m", 0.0),
                battery=m.get("battery", 1.0),
            )
            self.state["survivors"] = [
                {**s, "box": grid_box(s["x"], s["y"], self.home)} for s in m["detections"]
            ]

    def set_pose(self, x, y, h):
        with self.lock:
            self.state["pose"] = [round(x, 3), round(y, 3), round(h, 3)]
            t = self.state["trail"]
            if not t or math.dist(t[-1], (x, y)) >= 0.08:
                if t and math.dist(t[-1], (x, y)) < 1.0:
                    self.state["distance_m"] = round(
                        self.state["distance_m"] + math.dist(t[-1], (x, y)), 2
                    )
                t.append([round(x, 2), round(y, 2)])

    def set(self, **k):
        with self.lock:
            self.state.update(k)

    def replan(self):
        with self.lock:
            s = [dict(v) for v in self.state["survivors"]]
            g = self.grid
            key = (self.version, tuple((v["id"], v["x"], v["y"]) for v in s))
        if g is None or not s or key == self.planned:
            return False
        r = plan_rescue(*g, (0.0, 0.0), s)
        tidy = lambda v: {**v, "path": [[round(a, 2) for a in p] for p in v["path"]]}
        r["each"] = {str(k): tidy(v) for k, v in r["each"].items()}
        r["tour"] = r["tour"] and tidy(r["tour"])
        self.planned = key
        self.set(rescue=r)
        return True

    def snapshot(self):
        with self.lock:
            return json.dumps(self.state)

    def report(self):
        uri = lambda kind, b: f"data:image/{kind};base64," + base64.b64encode(b).decode()
        with self.lock:
            data = {
                "state": self.state,
                "map": uri("png", self.png),
                "camera": uri("jpeg", self.jpg) if self.jpg else "",
            }
        return PAGE.read_text().replace("/*SNAPSHOT*/null", json.dumps(data).replace("</", "<\\/"))


def serve(store, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.path.split("?")[0]
            kind, body = {
                "/": ("text/html; charset=utf-8", lambda: PAGE.read_bytes()),
                "/state.json": ("application/json", lambda: store.snapshot().encode()),
                "/map.png": ("image/png", lambda: store.png),
                "/camera.jpg": ("image/jpeg", lambda: store.jpg),
            }.get(path, (None, None))
            data = body() if body else b""
            self.send_response(200 if data else 404)
            if data:
                self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):

            ok = self.path == "/abort" and self.headers.get("X-AirMouse") == "land"
            if ok:
                store.abort = True
            self.send_response(200 if ok else 403)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--home", type=float, nargs=2, default=(0.625, 0.625))
    a, ros = p.parse_known_args()
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from nav_msgs.msg import OccupancyGrid, Path as RosPath
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool, Empty, String
    from tf2_ros import Buffer, TransformListener, TransformException

    store = Store(tuple(a.home))
    out = Path(os.environ["AIRMOUSE_RUN_LOG"])

    class Dashboard(Node):
        def __init__(self):
            super().__init__("airmouse_dashboard")
            q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.buffer = Buffer(node=self)
            self.listener = TransformListener(self.buffer, self)
            self.ended = None
            self.create_subscription(OccupancyGrid, "/map", self.on_map, q)
            self.create_subscription(
                String, "/mission/status", lambda m: store.set_mission(json.loads(m.data)), q
            )
            self.create_subscription(
                Image, "/vision/annotated", self.on_image, qos_profile_sensor_data
            )
            self.create_subscription(
                RosPath,
                "/plan",
                lambda m: store.set(
                    plan=[
                        [round(v.pose.position.x, 2), round(v.pose.position.y, 2)]
                        for v in m.poses[::3] + m.poses[-1:]
                    ]
                ),
                1,
            )
            self.create_subscription(
                String,
                "/trial/judge",
                lambda m: store.set(touches=json.loads(m.data)["wall_touches"]),
                1,
            )
            self.beat = self.create_publisher(Empty, "/gcs/heartbeat", 1)
            self.stop = self.create_publisher(Bool, "/mission/abort", 1)
            self.create_timer(1.0, lambda: self.beat.publish(Empty()))
            self.create_timer(0.2, self.tick)

        def on_map(self, m):
            if m.info.width and m.info.height:
                store.set_map(
                    np.asarray(m.data, np.int16).reshape(m.info.height, m.info.width),
                    (m.info.origin.position.x, m.info.origin.position.y),
                    m.info.resolution,
                )

        def on_image(self, m):
            ok, j = cv2.imencode(
                ".jpg",
                np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3),
                [cv2.IMWRITE_JPEG_QUALITY, 85],
            )
            if ok:
                store.jpg = j.tobytes()

        def tick(self):
            if store.abort:
                self.stop.publish(Bool(data=True))
            try:
                t = self.buffer.lookup_transform("map", "base_link", Time()).transform
            except TransformException:
                return
            q = t.rotation
            store.set_pose(
                t.translation.x,
                t.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
            )

    def planner():
        saved = False
        while True:
            time.sleep(0.5)
            try:
                store.replan()
                s = json.loads(store.snapshot())
                if s["rescue"]:
                    (out / "rescue_plan.json").write_text(
                        json.dumps(
                            {
                                "survivors": s["survivors"],
                                "rescue": s["rescue"],
                                "elapsed_sim_seconds": s["elapsed"],
                            },
                            indent=1,
                        )
                    )
                if s["phase"] == "terminal" and not saved:
                    (out / "mission_report.html").write_text(store.report())
                    saved = True
            except Exception as e:
                print("dashboard planner:", repr(e), flush=True)

    serve(store, a.port)
    print(f"Dashboard: http://localhost:{a.port}", flush=True)
    threading.Thread(target=planner, daemon=True).start()
    rclpy.init(args=ros)
    node = Dashboard()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
