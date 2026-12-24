# Running on the Jetson

`launch_drone.py` is the Gazebo version. `launch_jetson.py` is the real drone version. Both use the same search, map and flying code.

**Status:** tested on a Mac with a stand-in flight controller in Gazebo. Not yet run on a Jetson or with the real sensors.

## Start

Copy the `airmouse_drone` folder to the Jetson, install Docker, then:

```bash
./run_jetson.sh
```

This is bench mode. It reads the sensors and builds the map but never sends takeoff or movement commands. To allow flying:

```bash
./run_jetson.sh --fly
```

The program never arms the motors. The pilot arms and selects GUIDED on the transmitter, and it takes off about 2 seconds later. Switching out of GUIDED gives control back to the pilot until the program is restarted.

To see the dashboard on a laptop:

```bash
ssh -L 8770:localhost:8770 USER@JETSON
```

Then open http://localhost:8770.

## Ports

| Part | Default | Option |
|---|---|---|
| Cube Orange | `/dev/ttyACM0` | `--cube` `--cube-baud` |
| RPLIDAR C1 | `/dev/ttyUSB0` | `--lidar` `--lidar-yaw` |
| TF mini | `/dev/ttyUSB1` | `--tfmini` |
| Camera | `/dev/video0` | `--camera` `--camera-fov` |

USB numbers can swap after a restart. Names under `/dev/serial/by-id/` stay the same.

The height sensor sits about 14 cm above the ground, so it must be able to read that close. The first TF mini cannot read under 30 cm. The TFmini-S and TFmini Plus can.

## Cube Orange settings (ArduCopter)

Check these against the ArduPilot docs for your version.

| Setting | Value | Why |
|---|---|---|
| `VISO_TYPE` | 1 | Take position from the Jetson |
| `EK3_SRC1_POSXY` `VELXY` `POSZ` `VELZ` `YAW` | 6 | Use it for everything, no GPS |
| `GPS1_TYPE` | 0 | Indoors |
| `COMPASS_USE` `USE2` `USE3` | 0 | Compass is unreliable indoors |
| `GUID_OPTIONS` | 1 | Lets the pilot arm in GUIDED |
| `BATT_MONITOR` | your power module | Will not fly without a battery reading |

## Before the first flight

1. Props off, bench mode. Lift and turn the drone by hand and check that the map and height follow.
2. Put a box in front of the drone. If it shows on another side of the map, fix `--lidar-yaw`.
3. Props on, hover by hand with the transmitter and check there is enough throttle left.
4. First `--fly` in a net or a wide space, with one person on the transmitter ready to switch out of GUIDED.

## Tests

```bash
python3 -m unittest test_jetson
```
