FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
    git python3-pip python3-opencv python3-serial python3-scipy \
    python3-colcon-common-extensions ros-jazzy-tf2-ros-py ros-jazzy-visualization-msgs \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --break-system-packages pymavlink ultralytics

RUN git clone --depth 1 https://github.com/Slamtec/sllidar_ros2.git /ws/src/sllidar_ros2 \
    && . /opt/ros/jazzy/setup.sh && cd /ws && colcon build --packages-select sllidar_ros2

COPY . /airmouse
WORKDIR /airmouse
ENV YOLO_OFFLINE=true
CMD ["bash", "-c", "source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && exec python3 launch_jetson.py $AIRMOUSE_ARGS"]
