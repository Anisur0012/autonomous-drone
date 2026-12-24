#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PIXI_CACHE_DIR="$PWD/.pixi-cache"
export RATTLER_CACHE_DIR="$PWD/.rattler-cache"
pixi install --locked
pixi run --locked colcon build --base-paths upstream/m-explore-ros2/explore_lite_msgs upstream/m-explore-ros2/explore --merge-install --cmake-args -DBUILD_TESTING=OFF
