---
title: "airmouse drone"
description: "making a drone that can search a maze by itself and find survivors there are 18 entries and around 29 hours worked"
created_at: "2026-12-24"
---

## November 8, 2026: what if a drone could search a building by itself

> making a drone that can search a maze by itself and find survivors there are 18 entries and around 29 hours worked

i had this problem in my mind that if people are stuck inside a building and its not safe to go in can a small drone go in alone and tell where they are so first i just sat and planned what the drone should do

- go inside a place it has never seen
- make a map while moving
- find the survivors and mark them on the map
- come back home by itself

i kept the test arena 15 x 15 m with 6 survivors and paths around 1 m wide  
also decided to test everything on a small ground robot first bcz if that cant do it then the drone also cant  
i dont remember the exact day of this one and the parts one but both were a little before the cad

![my first plan in the notebook](docs/journal/notebook_plan.jpg)

**Total time spent: 2h**

## November 9, 2026: searching what parts to use

went with the f450 frame bcz its cheap and easy to get then rplidar c1 for the map and a camera to see the survivors and tf mini for height and cube orange for flying and a jetson for the heavy work the drone has to carry all of this so weight matters a lot

![some of the parts i used in the cad](docs/journal/cad_parts.png)

**Total time spent: 4h**

## November 11, 2026: making the cad

this one is a mix some parts i modelled and some i downloaded and then i put the whole f450 together in fusion frame motors props jetson cube camera tf mini and the power board all had to fit on such a small frame jetson went on top and the camera is on the front so it can see properly  
[cad file is here](cad/)

![full f450 assembly](docs/journal/cad_f450.png)

**Total time spent: 3h**

## December 21, 2026: getting gazebo to run on mac

most people use ubuntu for this but i have a mac so i ran ros 2 jazzy and gazebo harmonic directly on it without any virtual machine made a small robot with 2 wheels and a simulated lidar and drove it manually lidar and odometry both were giving data so the base was working but the robot had no brain yet

![gazebo running on my mac this is the bigger arena i made later](docs/journal/gazebo_on_mac.png)

**Total time spent: 2h**

## December 21, 2026: first time it moved alone

now it makes a map from the lidar and picks a place it hasnt seen and goes there using A* it finished the small maze and came back home also but the maze was too small to prove anything and it was going to same places again sometimes

![first map of the small maze](docs/journal/v2_first_map.png)

**Total time spent: 3h**

## December 22, 2026: bigger maze broke the map and slam fixed it

made a 24 x 24 m maze and the map became so bad walls were bent and doubled and rooms were on top of each other i made it remember where it already went so it dosent repeat that helped a little but the map was still wrong the real problem was wheel odometry small errors keep adding up and after some time the robot dosent know where it is

![walls all bent](docs/journal/v3_distorted_map.png)

changed my own mapping to slam toolbox it matches the lidar scans and corrects the position so the walls came straight you can see the diffrence from the last picture but it reached the far end and still didnt know it should stop

![same type of maze but with slam](docs/journal/v5_slam_map.png)

**Total time spent: 2h**

## December 22, 2026: teaching it to see survivors

put a camera on the robot and 6 dummies in the maze trained a small yolo11n model on simulated pictures of the dummy with only one class called survivor_dummy it was detecting good but a box on the camera dosent tell where the survivor is on the map and that was the next problem

![yolo finding the dummies](docs/journal/v6_yolo_validation.png)

**Total time spent: 2.5h**

## December 22, 2026: it says searching but not moving

joined everything together map + camera + survivor count + timer + return home first run the tracker crashed second run yolo didnt start bcz torch was missing then finally it started and the robot just sat at home with SEARCHING on the screen and 0/6

![stuck at home](docs/journal/v7_stuck_at_home.png)

**Total time spent: 1.5h**

## December 22, 2026: first full mission and then counting the same survivor again

6/6 survivors and it came back home first time everything worked together but it took 40 min 24 sec and i wanted under 20

![maze in gazebo](docs/journal/v7_gazebo_maze.png)

![6/6 in 40:24](docs/journal/v7_complete_40m24s.png)

made the arena 15 x 15 m with 8 rooms and 6 survivors at 4:54 it said 5 survivors found but the markers were all together in few rooms so it was counting the same dummy many times so now it checks if there is already a marker near that place and when a room has its survivor it leaves that room and goes to next

![too many markers in same rooms](docs/journal/v8_duplicate_survivors.png)

**Total time spent: 2h**

## December 22, 2026: under 10 minutes

slam toolbox crashed in the middle also so had to make the slam settings more stable after that it did 6/6 and back home in 9 min 49 sec from 40 min to this but the arena is smaller now also so its not only bcz of the code

![6/6 in 9:49](docs/journal/v8_complete_09m49s.png)

**Total time spent: 1h**

## December 22, 2026: made it harder and it failed again

the 9:49 run was too easy bcz robot was smaller than the real drone and the paths were wide so i made the robot 62 x 62 cm and the paths around 1.2 m only 29 cm left on each side it ended the mission at 13:51 with 1/6 and then another run was at 4/6 after 27 min and still searching

![ended with only 1/6](docs/journal/v9_early_return.png)

![4/6 after 27 min](docs/journal/v9_4_of_6.png)

**Total time spent: 1h**

## December 22, 2026: seeing the survivor but not counting and leaving my own planner

the dummy is right infront of the camera and yolo is showing the box and still 0/6 it was not confirming while the robot was moving changed it so it can confirm when moving slow

![survivor on camera but count is 0](docs/journal/v9_seen_not_confirmed.png)

i was fixing one thing and another thing was breaking it kept changing its goal in the middle and going on the same paths again so i stopped and moved to nav2 which is already made for this with m-explore for exploring first try the explorer crashed on mac bcz of some python linking error after fixing that it drove 40.86 m and made a good map

![nav2 with the green points it wants to explore](docs/journal/v10_nav2_frontiers.png)

**Total time spent: 2h**

## December 23, 2026: nav2 with survivors only 3/6

put the survivor part back on nav2 at 45 min it said mission incomplete and it got only 3/6 the path also got broken you can see it going here and there it was mapping the rooms with lidar but not really looking inside with the camera map is complete dosent mean every room is checked

![only 3/6 and the path is all over the place](docs/journal/v11_nav2_3_of_6.png)

**Total time spent: 1h**

## December 23, 2026: 6/6 with the big robot

now it finds all 6 and comes home in 17 min 7 sec in the narrow paths and under the 20 min i wanted next run was faster and got all 6 in around 13 min but it stopped 4 m away from home so i am not counting that one as complete

![second run 6/6 but not home](docs/journal/v11_car_6_of_6.png)

[full report of that run](mission_reports/car_2026-12-23_1348.html)

**Total time spent: 1h**

## December 23, 2026: now make it fly

changed the car to the f450 in gazebo a drone dosent stop like a car it drifts so it needed its own flying code and a wall shield that slows it when its near a wall in the first run it found 1 survivor but the gap to the wall was only 0.5 cm at one point no touch but too close so i made it slower max 0.5 m/s and tried again next two runs also didnt finish

![f450 flying between the walls in gazebo](docs/journal/drone_in_gazebo.png)

![dashboard when the drone just started searching](docs/journal/drone_dashboard_start.png)

**Total time spent: 2h**

## December 23, 2026: drone finds all 6 and 7 inch props are ready

4th run worked 6/6 and landed at home in 9 min 28 sec and no wall touch this was with 10 inch props and the smallest gap was 14.8 cm

![drone run with 10 inch props](docs/journal/drone_10inch_09m28s.png)

[full report](mission_reports/drone_10inch_2026-12-23_1502.html)

changed to 7 inch props so the drone gets smaller first run 9:49 and the next one 8:59 and both 6/6 and landed at home with no wall touch 7 inch is working perfect in the simulation so now the code is ready to go on the real drone

![best run 8:59](docs/journal/drone_7inch_08m59s.png)

[9:49 run](mission_reports/drone_7inch_2026-12-23_1517.html) and [8:59 run](mission_reports/drone_7inch_2026-12-23_1604.html)

**Total time spent: 3h**

## December 24, 2026: making it run on the jetson

till now everything was only for gazebo on my mac so made one more version which i can just shift to the jetson and run the gazebo one is still there and both use the same search and flying code only the sensors part is different in the jetson one it reads the real rplidar and tf mini and camera and talks to the cube orange normally it only reads the sensors and dosent move anything it flies only if i start it with fly and arm it myself from the remote and if i change the mode on the remote it gives me the control back tested it on mac with a fake cube in gazebo next is the real jetson

![the jetson it will run on](docs/journal/cad_jetson.png)

[how to run it on jetson](code/airmouse_drone/JETSON.md)

**Total time spent: 2.5h**

## December 24, 2026: setting up the repo

everything was in random folders on my mac so i put it all in one repo code is in the code folder the f450 step file is in cad and the reports of old runs are in mission_reports and all the pictures are in docs cleaned the code also and removed the things which were not needed then wrote this journal from my screenshots and the run files so i can remember what broke and how it got fixed

![the repo on github](docs/journal/github_repo.png)

**Total time spent: 1h**
