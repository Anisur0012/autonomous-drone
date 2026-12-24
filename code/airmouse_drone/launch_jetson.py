#!/usr/bin/env python3

import argparse
import datetime
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from jetson_hardware import options

HERE = Path(__file__).resolve().parent


def commands(a):
    py = sys.executable
    hw = []
    for k in ("cube", "cube_baud", "lidar", "lidar_yaw", "tfmini", "camera", "camera_fov"):
        hw.append(f"--{k.replace('_', '-')}={getattr(a, k)}")
    if a.fly:
        hw.append("--fly")
    part = lambda n: [py, "jetson_hardware.py", n, *hw]
    c1 = [
        "ros2",
        "run",
        "sllidar_ros2",
        "sllidar_node",
        "--ros-args",
        "-p",
        f"serial_port:={a.lidar}",
        "-p",
        "serial_baudrate:=460800",
        "-p",
        "scan_mode:=Standard",
        "-p",
        "angle_compensate:=true",
        "-r",
        "scan:=/scan_c1",
    ]
    vision = [
        py,
        "vision_node.py",
        "--worker-python",
        a.worker_python,
        "--weights",
        str(HERE / "survivor_best.pt"),
        "--confidence",
        ".50",
    ]
    return [
        ("rplidar", c1),
        ("lidar", part("lidar")),
        ("height", part("height")),
        ("camera", part("camera")),
        ("cube", part("cube")),
        ("perception", [py, "perception_node.py"]),
        ("tracker", [py, "tracker.py"]),
        ("vision", vision),
        ("dashboard", [py, "dashboard.py", "--port", str(a.port)]),
        ("autopilot", [py, "autopilot_node.py"]),
    ]


def main():
    p = argparse.ArgumentParser(description="AirMouse on the real drone (Jetson).")
    options(p)
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--worker-python", default=sys.executable)
    p.add_argument("--dry-run", action="store_true", help="Print the commands and exit")
    a = p.parse_args()
    if a.dry_run:
        for n, c in commands(a):
            print(f"{n}: {' '.join(c)}")
        return
    missing = [d for d in (a.cube, a.lidar, a.tfmini, a.camera) if not os.path.exists(d)]
    if missing:
        raise SystemExit("Not connected: " + ", ".join(missing))
    logs = HERE / "runs" / datetime.datetime.now().strftime("jetson-%Y%m%d-%H%M%S")
    logs.mkdir(parents=True)
    env = dict(
        os.environ,
        AIRMOUSE_RUN_LOG=str(logs),
        ROS_LOG_DIR=str(logs / "ros"),
        AIRMOUSE_HARDWARE="1",
        AIRMOUSE_CAMERA_FOV=str(min(1.4, math.radians(a.camera_fov) * 0.9)),
        PYTHONUNBUFFERED="1",
    )
    procs = []
    print("Logs:", logs)
    print("FLIGHT MODE" if a.fly else "Bench mode: sensors only, movement commands are off")
    try:
        for n, c in commands(a):
            with (logs / f"{n}.log").open("w") as f:
                q = subprocess.Popen(
                    c, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
                )
            procs.append((n, q))
        print(f"Dashboard: http://localhost:{a.port}   Ctrl+C stops everything.")
        told = ""
        down = set()
        while True:
            time.sleep(1)
            for n, q in procs:
                if q.poll() is not None and n not in down:
                    down.add(n)
                    print(f"{n} stopped, see {logs / n}.log")
                    if not a.fly:
                        return
            f = logs / "mission.json"
            m = json.loads(f.read_text()) if f.exists() else {}
            if m.get("detail", "") != told:
                told = m["detail"]
                print(f"{m['survivors']}/6 {told}")
    except KeyboardInterrupt:
        pass
    finally:
        stop = lambda q: q.poll() is None and os.killpg(q.pid, signal.SIGINT)
        for n, q in procs:
            if n == "autopilot":
                stop(q)
        if a.fly:
            print("Landing if in the air, keep the RC transmitter ready")
            time.sleep(12)
        for _, q in procs:
            stop(q)
        end = time.monotonic() + 6
        for _, q in procs:
            try:
                q.wait(max(0.1, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(q.pid, signal.SIGKILL)
        print("Stopped. Logs:", logs)


if __name__ == "__main__":
    main()
