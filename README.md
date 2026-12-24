# airmouse drone

**f450 drone that searches a maze by itself and finds survivors**  
it goes inside a place it has never seen and makes a map and finds 6 survivors and comes back home alone right now its working in gazebo and not flown for real yet

[journal](JOURNAL.md) · [cad](cad/) · [wiring](#wiring) · [drone code](code/airmouse_drone/) · [car code](code/airmouse_nav2/) · [run on jetson](code/airmouse_drone/JETSON.md) · [mission reports](mission_reports/)

![drone map after finding all 6 survivors](docs/journal/drone_7inch_08m59s.png)

## from cad to flying

| cad | in gazebo | finding survivors |
|:---:|:---:|:---:|
| ![f450 cad](docs/journal/cad_f450.png) | ![drone in the maze](docs/journal/drone_in_gazebo.png) | ![yolo finding the dummies](docs/journal/v6_yolo_validation.png) |
| [making the cad](JOURNAL.md#november-11-2026-making-the-cad) | [now make it fly](JOURNAL.md#december-23-2026-now-make-it-fly) | [teaching it to see](JOURNAL.md#december-22-2026-teaching-it-to-see-survivors) |

the lidar makes the map and tells the drone where it is and the camera looks for survivors with a small yolo model when it sees one it goes near and confirms it and marks it on the map after all 6 it comes back and lands at home there is also a wall shield which slows it when its near a wall

i first made it on a ground robot and then changed it to the drone so both codes are here

## results

all of these are in simulation in the same 15 x 15 m arena

| run | survivors | time | smallest gap to wall |
|---|:---:|:---:|:---:|
| ground robot 62 cm | 6/6 and home | 17:07 | not measured |
| drone 10 inch props | 6/6 and home | 9:28 | 14.8 cm |
| drone 7 inch props | 6/6 and home | 9:49 | 16.6 cm |
| drone 7 inch props again | 6/6 and home | 8:59 | 15.1 cm |

no wall touch in any of the 3 drone runs to see the full map of a run download the html file from [mission_reports](mission_reports/) and open it in browser

## how to run it

i made this on an apple silicon mac so these steps are for that you need [pixi](https://pixi.sh) and [gazebo harmonic](https://gazebosim.org/docs/harmonic/install_osx/) and python 3.12 from python.org

first time only

```sh
python3.12 -m pip install ultralytics opencv-python
./code/airmouse_nav2/setup.sh
```

then start the drone

```sh
python3 code/airmouse_drone/launch_drone.py
```

gazebo opens and the dashboard comes at http://localhost:8770 and ctrl+c stops everything

![dashboard](docs/journal/drone_dashboard_start.png)

for the ground robot use this

```sh
python3 code/airmouse_nav2/launch_trial.py
```

## on the real drone

the jetson version uses the same search and flying code but reads the real sensors and talks to the cube orange copy the `airmouse_drone` folder to the jetson and install docker and run

```sh
./run_jetson.sh
```

this only reads the sensors and dosent move anything to fly you have to add `--fly` and arm it yourself from the remote its tested on mac with a fake cube but not on the real jetson yet so read [JETSON.md](code/airmouse_drone/JETSON.md) first

## cad and parts

the full f450 is in [cad](cad/) as a step file so you can open it in any cad software some parts i modelled and some are downloaded

![parts used](docs/journal/cad_parts.png)

- f450 frame
- cube orange for flying
- jetson for the map and camera work
- rplidar c1 for the map
- tf mini for height
- camera to see survivors

## wiring

![wiring diagram](docs/wiring.webp)

mostly its just cables the only soldering is on the bottom plate and the power board red is plus and black is minus and blue is usb and yellow is signal

| from | to | how |
|---|---|---|
| battery 3s | power module | battery plug like xt60 |
| power module | f450 bottom plate | solder red on + and black on - |
| power module small cable | cube orange POWER1 | 6 pin cable it powers the cube and tells the battery level |
| bottom plate | 4 esc | solder red on + and black on - |
| each esc | its motor | 3 wires |
| each esc signal wire | cube MAIN OUT 1 to 4 | servo plug |
| bottom plate | 5v power board input | solder red on + and black on - |
| 5v power board output | jetson barrel jack | 5.5 x 2.1 mm plug with + in the center |
| rplidar c1 | jetson usb | the usb adapter of the lidar |
| camera d455 | jetson usb | usb 3 cable |
| tf mini plus | jetson usb | usb to ttl adapter |
| cube orange | jetson usb | micro usb cable |
| receiver | cube RCIN | servo cable for sbus or ppm receiver |

### steps

keep the props off and the battery out till everything is checked

1. solder the 4 esc and the power module and the 5v board wires on the bottom plate all red on + and all black on -
2. check with a multimeter that + and - of the plate are not touching each other
3. put the power module between the battery and the plate and put its small cable in POWER1 of the cube
4. connect the 3 wires of each esc to its motor any order is ok for now
5. put the esc signal wires in the cube like this the signal and ground both have to go in

| cube port | motor | spins |
|---|---|---|
| MAIN OUT 1 | front right | counter clockwise |
| MAIN OUT 2 | back left | counter clockwise |
| MAIN OUT 3 | front left | clockwise |
| MAIN OUT 4 | back right | clockwise |

6. before connecting the jetson plug the battery and measure the 5v board output it should be 5v then remove the battery and connect it to the barrel jack
7. on the jetson nano put the jumper on J48 or it wont take power from the barrel jack
8. connect the tf mini to the usb to ttl adapter 5v to 5v and gnd to gnd and tx to rx and rx to tx the adapter should be 3.3v logic and the wire colours are not same on every tf mini so check the paper that comes with it
9. put the lidar and camera and tf mini adapter and cube in the 4 usb ports of the jetson
10. connect the receiver to RCIN of the cube
11. plug the battery and do the motor test in mission planner with props still off if a motor spins the wrong way swap any 2 of its 3 wires

**dont use the power board from the cad for the jetson nano** the one in the picture is a step up board which starts from 10v and it can burn the jetson use a step down one which gives 5v and atleast 4a

the usb part matches the code and the power and motor part is the normal way for a cube drone but i have not powered the full thing yet so check your own parts also the motor order is from the [ardupilot page](https://ardupilot.org/copter/docs/connect-escs-and-motors.html) and the jetson power is from the [nvidia guide](https://developer.download.nvidia.com/embedded/L4T/r32-3-1_Release_v1.0/Jetson_Nano_Developer_Kit_User_Guide.pdf) after wiring go to [JETSON.md](code/airmouse_drone/JETSON.md) for the cube settings and the ports

## whats in the folders

- [code/airmouse_drone](code/airmouse_drone/) is the drone code for gazebo and jetson
- [code/airmouse_nav2](code/airmouse_nav2/) is the ground robot code and the arena and the drone needs this folder also so keep both together for gazebo
- [cad](cad/) is the f450 model
- [mission_reports](mission_reports/) are the reports of old runs
- [JOURNAL.md](JOURNAL.md) is how i made it and what all broke


