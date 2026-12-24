#!/usr/bin/env python3

import argparse
import datetime
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE.parent / "airmouse_nav2"


def main():
    p = argparse.ArgumentParser(
        description="AirMouse drone: F450 autonomous search in Gazebo with a live ground station."
    )
    p.add_argument("--headless", action="store_true", help="No Gazebo window")
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--domain", type=int, default=secrets.randbelow(25) + 76)
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--arena", default=str(ENV / "arena_mission.sdf"))
    p.add_argument("--stop-when-done", action="store_true")
    p.add_argument(
        "--worker-python", default="/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
    )
    a = p.parse_args()
    py = ENV / ".pixi/envs/default/bin/python"
    pixi = shutil.which("pixi") or "/opt/homebrew/bin/pixi"
    gz = shutil.which("gz") or "/opt/homebrew/bin/gz"
    if not py.exists():
        raise SystemExit(f"ROS environment missing in {ENV}")
    logs = HERE / "runs" / (datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}")
    logs.mkdir(parents=True)
    env = dict(
        os.environ,
        ROS_DOMAIN_ID=str(a.domain),
        GZ_PARTITION="drone_" + uuid.uuid4().hex,
        ROS_LOG_DIR=str(logs / "ros"),
        AIRMOUSE_RUN_LOG=str(logs),
        PIXI_CACHE_DIR=str(ENV / ".pixi-cache"),
        RATTLER_CACHE_DIR=str(ENV / ".rattler-cache"),
    )
    ros = [
        pixi,
        "run",
        "--locked",
        "--manifest-path",
        str(ENV / "pixi.toml"),
        "bash",
        "-c",
        'cd "$1"; source "$2/install/local_setup.bash"; shift 2; exec "$@"',
        "bash",
        str(HERE),
        str(ENV),
    ]
    sim = ["--ros-args", "-p", "use_sim_time:=true"]
    procs = []

    def start(name, cmd, critical=True):
        with (logs / f"{name}.log").open("w") as f:
            procs.append(
                (
                    name,
                    subprocess.Popen(
                        cmd,
                        cwd=HERE,
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    ),
                    critical,
                )
            )

    def check():
        for n, q, c in procs:
            if c and q.poll() is not None:
                raise RuntimeError(f"{n} stopped ({q.returncode}); see {logs / n}.log")

    try:
        subprocess.run(
            [sys.executable, "build_world.py", a.arena, str(HERE / "arena_drone.sdf")],
            cwd=HERE,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        print("Logs:", logs, flush=True)
        start("gazebo", [gz, "sim", "-s", "-r", "-v", "2", str(HERE / "arena_drone.sdf")])
        if not a.headless:
            start("gazebo-window", [gz, "sim", "-g", "-v", "2"], False)
        g = lambda t, r, z, d: f"{t}@{r}{d}{z}"
        start(
            "bridge",
            ros
            + [
                "ros2",
                "run",
                "ros_gz_bridge",
                "parameter_bridge",
                *[
                    g(t, r, z, "[")
                    for t, r, z in (
                        ("/scan_raw", "sensor_msgs/msg/LaserScan", "gz.msgs.LaserScan"),
                        ("/height_raw", "sensor_msgs/msg/LaserScan", "gz.msgs.LaserScan"),
                        ("/imu", "sensor_msgs/msg/Imu", "gz.msgs.IMU"),
                        ("/truth", "nav_msgs/msg/Odometry", "gz.msgs.Odometry"),
                        ("/touch", "ros_gz_interfaces/msg/Contacts", "gz.msgs.Contacts"),
                        ("/camera/image", "sensor_msgs/msg/Image", "gz.msgs.Image"),
                        ("/clock", "rosgraph_msgs/msg/Clock", "gz.msgs.Clock"),
                    )
                ],
                *[
                    g(t, r, z, "]")
                    for t, r, z in (
                        ("/drone/cmd_vel", "geometry_msgs/msg/Twist", "gz.msgs.Twist"),
                        ("/drone/enable", "std_msgs/msg/Bool", "gz.msgs.Boolean"),
                    )
                ],
            ],
        )
        for n, f in (
            ("perception", "perception_node.py"),
            ("sim_cube", "sim_cube.py"),
            ("judge", "judge.py"),
            ("tracker", "tracker.py"),
        ):
            start(n, ros + ["python", f] + sim)
        start(
            "vision",
            ros
            + [
                "python",
                "vision_node.py",
                "--worker-python",
                a.worker_python,
                "--weights",
                str(HERE / "survivor_best.pt"),
                "--confidence",
                ".50",
            ]
            + sim,
        )
        start("dashboard", ros + ["python", "dashboard.py", "--port", str(a.port)] + sim, False)
        start("autopilot", ros + ["python", "autopilot_node.py"] + sim)
        print(f"[DASHBOARD] http://localhost:{a.port}   Ctrl+C here stops everything.", flush=True)
        t = time.monotonic()
        opened = False
        told = False
        while not a.seconds or time.monotonic() - t < a.seconds:
            check()
            time.sleep(1)
            f = logs / "mission.json"
            if not opened and not a.headless and time.monotonic() - t > 6:
                subprocess.run(["open", f"http://localhost:{a.port}"])
                opened = True
            if not told and f.exists() and json.loads(f.read_text())["phase"] == "terminal":
                time.sleep(4)
                told = True
                m = json.loads(f.read_text())
                j = json.loads((logs / "judge.json").read_text())
                print(
                    f"[RESULT] {m['status']}: {m['survivors']}/6 in {m['elapsed_sim_seconds'] / 60:.1f} min, wall touches {j['wall_touches']}, smallest gap {j['smallest_gap_cm']} cm. {m['detail']}",
                    flush=True,
                )
                if a.stop_when_done:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        for _, q, _ in reversed(procs):
            if q.poll() is None:
                try:
                    os.killpg(q.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
        end = time.monotonic() + 8
        for _, q, _ in procs:
            try:
                q.wait(max(0.1, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(q.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        print("Stopped. Logs:", logs, flush=True)


if __name__ == "__main__":
    main()
