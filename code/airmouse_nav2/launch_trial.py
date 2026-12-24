#!/usr/bin/env python3

import argparse
import datetime
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
import secrets
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(
        description="Isolated native ROS 2 Jazzy + Nav2 + m-explore-ros2 experiment."
    )
    p.add_argument("--headless", action="store_true")
    p.add_argument("--no-vision", action="store_true", help="Run the mapping-only baseline")
    p.add_argument(
        "--worker-python", default="/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
    )
    p.add_argument("--weights", default=str(HERE / "survivor_best.pt"))
    p.add_argument("--domain", type=int, default=secrets.randbelow(25) + 76)
    p.add_argument(
        "--seconds",
        type=float,
        default=0,
        help="Stop after this many wall seconds of exploration; 0=run until Ctrl+C",
    )
    p.add_argument("--dashboard-port", type=int, default=8770)
    p.add_argument(
        "--home",
        type=float,
        nargs=2,
        default=(0.625, 0.625),
        metavar=("X", "Y"),
        help="Launch point in metres from the arena corner, for 1 m grid boxes",
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not 0 <= a.domain <= 101 or a.seconds < 0:
        p.error("Invalid domain or timeout")
    pixi = shutil.which("pixi") or "/opt/homebrew/bin/pixi"
    gz = shutil.which("gz") or "/opt/homebrew/bin/gz"
    if not (HERE / "install/lib/explore_lite/explore").is_file():
        raise SystemExit("Run ./setup.sh first.")
    if not a.no_vision and (not Path(a.worker_python).is_file() or not Path(a.weights).is_file()):
        p.error("YOLO Python or weights missing; supply --worker-python and --weights")
    env = os.environ.copy()
    env.update(
        ROS_DOMAIN_ID=str(a.domain),
        GZ_PARTITION="nav2_trial_" + uuid.uuid4().hex,
        PIXI_CACHE_DIR=str(HERE / ".pixi-cache"),
        RATTLER_CACHE_DIR=str(HERE / ".rattler-cache"),
    )
    logs = (
        HERE / "runs" / (datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid()))
    )
    logs.mkdir(parents=True)
    env["ROS_LOG_DIR"] = str(logs / "ros")
    env["AIRMOUSE_RUN_LOG"] = str(logs)
    ros = [
        pixi,
        "run",
        "--locked",
        "bash",
        "-c",
        'source "$1/install/local_setup.bash"; shift; exec "$@"',
        "bash",
        str(HERE),
    ]
    sim = ["--ros-args", "-p", "use_sim_time:=true"]
    processes = []

    def check():
        for name, proc, critical in processes:
            if critical and proc.poll() is not None:
                raise RuntimeError(f"{name} exited ({proc.returncode}); see {logs / name}.log")
            if critical and name in ("slam", "nav2"):
                if any(
                    marker in (logs / (name + ".log")).read_text(errors="replace")
                    for marker in (
                        "process has died",
                        "Failed to re-establish connection from a server crash after maximum timeout.",
                    )
                ):
                    raise RuntimeError(f"{name} child failed; see {logs / name}.log")

    def start(name, cmd, critical=True):
        if a.dry_run:
            print(name, cmd)
            return
        with (logs / (name + ".log")).open("w") as f:
            proc = subprocess.Popen(
                cmd, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
            )
        processes.append((name, proc, critical))
        print(f"[STARTED] {name}: {proc.pid}", flush=True)

    def gate(name, cmd, timeout):
        if a.dry_run:
            print(name, cmd)
            return
        with (logs / (name + ".log")).open("w") as f:
            proc = subprocess.Popen(
                cmd, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
            )
        processes.append((name, proc, False))
        deadline = time.monotonic() + timeout
        while proc.poll() is None and time.monotonic() < deadline:
            check()
            time.sleep(0.2)
        if proc.poll() != 0:
            raise RuntimeError(f"{name} failed/timed out; see {logs / name}.log")
        print("[READY]", name, flush=True)

    print("ROS domain:", a.domain, "Logs and benchmark:", logs, flush=True)
    try:
        gate("configure", ros + ["python", "configure.py", str(logs / "nav2.yaml")], 30)
        start(
            "gazebo-server",
            [
                gz,
                "sim",
                "-s",
                "-r",
                "-v",
                "3",
                str(HERE / ("arena.sdf" if a.no_vision else "arena_mission.sdf")),
            ],
        )
        if not a.headless:
            start("gazebo-gui", [gz, "sim", "-g", "-v", "3"], False)
        start(
            "bridge",
            ros
            + [
                "ros2",
                "run",
                "ros_gz_bridge",
                "parameter_bridge",
                "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            ]
            + ([] if a.no_vision else ["/camera/image@sensor_msgs/msg/Image[gz.msgs.Image"]),
        )
        gate("clock-check", ros + ["python", "clock_guard.py"], 100)
        start("tf", ros + ["python", "tf_relay.py"] + sim)
        start(
            "slam",
            ros
            + [
                "ros2",
                "launch",
                "slam_toolbox",
                "online_async_launch.py",
                "use_sim_time:=true",
                f"slam_params_file:={HERE / 'slam_stable.yaml'}",
            ],
        )
        gate("slam-ready", ros + ["python", "ready.py", "slam"] + sim, 110)
        if not a.headless:
            start(
                "rviz",
                ros
                + ["rviz2", "-d", str(HERE / ("trial.rviz" if a.no_vision else "mission.rviz"))]
                + sim,
                False,
            )
        start(
            "nav2",
            ros
            + [
                "ros2",
                "launch",
                str(logs / "navigation_launch.py"),
                "use_sim_time:=true",
                "autostart:=true",
                "use_composition:=False",
                f"params_file:={logs / 'nav2.yaml'}",
            ],
        )
        gate("nav2-ready", ros + ["python", "ready.py", "nav"] + sim, 110)
        start("benchmark", ros + ["python", "benchmark.py", str(logs / "benchmark.json")] + sim)
        if not a.no_vision:
            start("mission", ros + ["python", "mission_node.py"] + sim)
            start("survivor-tracker", ros + ["python", "tracker.py"] + sim)
            start(
                "survivor-yolo",
                ros
                + [
                    "python",
                    "vision_node.py",
                    "--worker-python",
                    a.worker_python,
                    "--weights",
                    a.weights,
                    "--confidence",
                    ".50",
                ]
                + sim,
            )
            start(
                "dashboard",
                ros
                + [
                    "python",
                    "dashboard.py",
                    "--port",
                    str(a.dashboard_port),
                    "--home",
                    *map(str, a.home),
                ]
                + sim,
                False,
            )
            gate("mission-ready", ros + ["python", "mission_ready.py"], 110)

        if a.no_vision:
            start(
                "explore",
                ros
                + [
                    "ros2",
                    "run",
                    "explore_lite",
                    "explore",
                    "--ros-args",
                    "--params-file",
                    str(HERE / "explore.yaml"),
                    "-p",
                    "return_to_init:=true",
                    "-p",
                    "pause_on_reach:=false",
                ],
            )
        if not a.dry_run:
            print(
                "[READY] "
                + ("Mapping-only exploration" if a.no_vision else "Six-survivor mission")
                + ". Ctrl+C stops the trial.",
                flush=True,
            )
            if not a.no_vision:
                print(f"[DASHBOARD] http://localhost:{a.dashboard_port}", flush=True)
                if not a.headless and sys.platform == "darwin":
                    subprocess.run(["open", f"http://localhost:{a.dashboard_port}"])
            t = time.monotonic()
            while not a.seconds or time.monotonic() - t < a.seconds:
                check()
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for name, proc, _ in reversed(processes):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 8
        for name, proc, _ in reversed(processes):
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        print("Trial stopped. Logs:", logs, flush=True)


if __name__ == "__main__":
    main()
