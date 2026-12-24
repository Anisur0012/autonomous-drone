#!/bin/bash
set -e
cd "$(dirname "$0")"
docker build -t airmouse .
mkdir -p runs
exec docker run -it --rm --init --network host --ipc host --privileged -v /dev:/dev \
  -v "$PWD/runs:/airmouse/runs" -e AIRMOUSE_ARGS="$*" airmouse
