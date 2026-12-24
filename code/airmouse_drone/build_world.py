import sys
import xml.etree.ElementTree as E
from pathlib import Path
from drone_config import *

HERE = Path(__file__).resolve().parent
MASS = 1.8
KF = 3.42e-6
MAXW = 1561.0
IXX, IYY, IZZ = 0.0165, 0.0175, 0.029


def mesh(name, color, n=None, pose="0 0 0 0 0 0", scale=1.0):
    return f'<visual name="{n or name}"><pose>{pose}</pose><geometry><mesh><uri>file://{HERE}/meshes/{name}.stl</uri><scale>{scale} {scale} 1</scale></mesh></geometry><material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse><specular>.2 .2 .2 1</specular></material></visual>'


def solid(kind, name, geo, pose, color=None):
    g = f"<geometry>{geo}</geometry>"
    return (
        f'<{kind} name="{name}"><pose>{pose}</pose>{g}'
        + (
            f"<material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material>"
            if color
            else ""
        )
        + f"</{kind}>"
    )


cyl = lambda r, l: f"<cylinder><radius>{r}</radius><length>{l}</length></cylinder>"
box = lambda *s: "<box><size>%s %s %s</size></box>" % s


def drone(x, y, z=REST_Z + 0.005):
    M = MOTOR_XY
    R = PROP_R + GUARD
    rot = [(M, -M, "ccw", 1), (-M, M, "ccw", 1), (M, M, "cw", -1), (-M, -M, "cw", -1)]
    b = (
        mesh("frame", ".12 .12 .14")
        + mesh("motors", ".55 .57 .60")
        + mesh("electronics", ".10 .36 .26")
        + mesh("camera", ".80 .82 .84", pose=f"{CAMERA_X - 0.113} 0 {CAMERA_Z} 0 0 0")
    )
    b += solid(
        "visual", "battery", box(0.128, 0.07, 0.045), "0 0 -.085 0 0 0", ".15 .32 .62"
    ) + solid("visual", "c1_body", cyl(0.028, 0.041), f"0 0 {LIDAR_Z - 0.005} 0 0 0", ".05 .05 .06")
    cols = []
    body = [("body", box(0.20, 0.13, 0.17), "0 0 .0 0 0 0")]
    for i, (px, py, _, _) in enumerate(rot):
        b += mesh("guard", ".06 .06 .07", f"guard{i}", f"{px} {py} .045 0 0 0", R / 0.1039)
        body.append((f"guard_c{i}", cyl(R, 0.05), f"{px} {py} .04 0 0 0"))
        body.append(
            (f"leg_c{i}", cyl(0.009, 0.15), f"{px * 0.75} {py * 0.75} {-REST_Z + 0.075} 0 0 0")
        )
        b += solid(
            "visual",
            f"leg{i}",
            cyl(0.007, 0.15),
            f"{px * 0.75} {py * 0.75} {-REST_Z + 0.075} 0 0 0",
            ".1 .1 .1",
        )
    for n, g, p in body:
        b += solid("collision", n, g, p)
        cols.append(f"<collision>{n}</collision>")
    lidar = lambda n, t, hz, pose, ns, a0, a1, rng, sd: (
        f'<sensor name="{n}" type="lidar"><pose>{pose}</pose><topic>{t}</topic><gz_frame_id>base_link</gz_frame_id><update_rate>{hz}</update_rate><always_on>true</always_on><lidar><scan><horizontal><samples>{ns}</samples><resolution>1</resolution><min_angle>{a0}</min_angle><max_angle>{a1}</max_angle></horizontal><vertical><samples>1</samples><resolution>1</resolution><min_angle>0</min_angle><max_angle>0</max_angle></vertical></scan><range><min>{rng[0]}</min><max>{rng[1]}</max><resolution>.01</resolution></range><noise><type>gaussian</type><mean>0</mean><stddev>{sd}</stddev></noise></lidar></sensor>'
    )
    noise = lambda sd, bias: (
        f'<noise type="gaussian"><mean>0</mean><stddev>{sd}</stddev><bias_mean>{bias}</bias_mean><bias_stddev>.0005</bias_stddev></noise>'
    )
    b += lidar(
        "c1",
        "/scan_raw",
        10,
        f"0 0 {LIDAR_Z} 0 0 0",
        500,
        -3.14159265,
        3.12902628,
        (0.05, 12),
        0.015,
    )
    b += lidar(
        "tfmini",
        "/height_raw",
        20,
        f"{TFMINI_X} 0 {TFMINI_Z} 0 1.5707963 0",
        3,
        -0.01,
        0.01,
        (0.05, 12),
        0.015,
    )
    b += f'<sensor name="survivor_camera" type="camera"><pose>{CAMERA_X} 0 {CAMERA_Z} 0 0 0</pose><topic>/camera/image</topic><always_on>true</always_on><update_rate>5</update_rate><camera><horizontal_fov>{CAMERA_HFOV}</horizontal_fov><image><width>{IMAGE_W}</width><height>{IMAGE_H}</height><format>R8G8B8</format></image><clip><near>.08</near><far>12</far></clip></camera></sensor>'
    b += (
        '<sensor name="imu" type="imu"><topic>/imu</topic><always_on>true</always_on><update_rate>100</update_rate><imu><angular_velocity>'
        + "".join(f"<{k}>{noise(0.004, 0.003)}</{k}>" for k in "xyz")
        + "</angular_velocity><linear_acceleration>"
        + "".join(f"<{k}>{noise(0.08, 0.05)}</{k}>" for k in "xyz")
        + "</linear_acceleration></imu></sensor>"
    )
    b += f'<sensor name="touch" type="contact"><always_on>true</always_on><update_rate>30</update_rate><topic>/touch</topic><contact>{"".join(cols)}<topic>/touch</topic></contact></sensor>'
    s = f'<model name="airmouse_drone"><pose>{x} {y} {z} 0 0 0</pose><link name="base_link"><inertial><mass>{MASS - 0.04}</mass><inertia><ixx>{IXX}</ixx><iyy>{IYY}</iyy><izz>{IZZ}</izz></inertia></inertial>{b}</link>'
    motors = ""
    conf = ""
    for i, (px, py, d, sign) in enumerate(rot):
        s += (
            f'<link name="rotor_{i}"><pose>{px} {py} .045 0 0 0</pose><inertial><mass>.01</mass><inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>2e-5</izz></inertia></inertial>'
            + mesh("prop", ".92 .92 .92", scale=PROP_R / 0.0889)
            + f'</link><joint name="rotor_{i}_joint" type="revolute"><parent>base_link</parent><child>rotor_{i}</child><axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>'
        )
        motors += f'<plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel"><robotNamespace>drone</robotNamespace><jointName>rotor_{i}_joint</jointName><linkName>rotor_{i}</linkName><turningDirection>{d}</turningDirection><timeConstantUp>.03</timeConstantUp><timeConstantDown>.04</timeConstantDown><maxRotVelocity>{MAXW}</maxRotVelocity><motorConstant>{KF}</motorConstant><momentConstant>.014</momentConstant><commandSubTopic>motors</commandSubTopic><actuator_number>{i}</actuator_number><rotorDragCoefficient>2e-5</rotorDragCoefficient><rollingMomentCoefficient>1e-7</rollingMomentCoefficient><motorSpeedPubTopic>motor_speed/{i}</motorSpeedPubTopic><rotorVelocitySlowdownSim>25</rotorVelocitySlowdownSim><motorType>velocity</motorType></plugin>'
        conf += f"<rotor><jointName>rotor_{i}_joint</jointName><forceConstant>{KF}</forceConstant><momentConstant>.014</momentConstant><direction>{sign}</direction></rotor>"
    k = (IXX / 0.0347563, IYY / 0.0458929, IZZ / 0.0977)
    s += (
        motors
        + f'<plugin filename="gz-sim-multicopter-control-system" name="gz::sim::systems::MulticopterVelocityControl"><robotNamespace>drone</robotNamespace><commandSubTopic>cmd_vel</commandSubTopic><motorControlPubTopic>motors</motorControlPubTopic><enableSubTopic>enable</enableSubTopic><comLinkName>base_link</comLinkName><velocityGain>2.7 2.7 2.7</velocityGain><attitudeGain>{2 * k[0]:.3f} {3 * k[1]:.3f} {0.15 * k[2]:.3f}</attitudeGain><angularRateGain>{0.4 * k[0]:.3f} {0.52 * k[1]:.3f} {0.18 * k[2]:.3f}</angularRateGain><maximumLinearAcceleration>1.5 1.5 2</maximumLinearAcceleration><rotorConfiguration>{conf}</rotorConfiguration></plugin>'
    )
    s += '<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher"><dimensions>3</dimensions><odom_topic>/truth</odom_topic><tf_topic>/truth_tf</tf_topic><odom_frame>world</odom_frame><robot_base_frame>base_link</robot_base_frame><odom_publish_frequency>20</odom_publish_frequency></plugin></model>'
    return E.fromstring(s)


def main(src, dst):
    t = E.parse(src)
    w = t.getroot().find("world")
    car = next(m for m in w.findall("model") if m.get("name") == "airmouse_car")
    x, y = car.findtext("pose").split()[:2]
    w.remove(car)
    for f, n in (
        ("gz-sim-imu-system", "gz::sim::systems::Imu"),
        ("gz-sim-contact-system", "gz::sim::systems::Contact"),
    ):
        w.insert(4, E.Element("plugin", filename=f, name=n))
    w.append(drone(float(x), float(y)))
    t.write(dst, encoding="utf-8", xml_declaration=True)
    print("wrote", dst)


if __name__ == "__main__":
    main(
        *(
            sys.argv[1:3]
            if len(sys.argv) > 2
            else (HERE.parent / "airmouse_nav2/arena_mission.sdf", HERE / "arena_drone.sdf")
        )
    )
