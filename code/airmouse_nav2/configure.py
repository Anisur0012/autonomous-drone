from pathlib import Path
import sys
from copy import deepcopy
import yaml
from ament_index_python.packages import get_package_share_directory


def generate(target):
    root = Path(get_package_share_directory("nav2_bringup"))
    data = yaml.safe_load((root / "params/nav2_params.yaml").read_text())

    def params(name):
        return data[name]["ros__parameters"]

    tree = (
        Path(get_package_share_directory("nav2_bt_navigator"))
        / "behavior_trees/navigate_w_recovery_and_replanning_only_if_path_becomes_invalid.xml"
    )
    assert tree.is_file()

    bt = tree.read_text()
    for old, new in (
        ('number_of_retries="6"', 'number_of_retries="2"'),
        ('          <Wait name="WaitRecovery" wait_duration="5.0"/>\n', ""),
        ('          <Spin name="SpinRecovery" spin_dist="1.57"/>\n', ""),
    ):
        assert bt.count(old) == 1
        bt = bt.replace(old, new)
    tree = Path(target).with_name("navigate.xml")
    tree.write_text(bt)
    params("bt_navigator")["default_nav_to_pose_bt_xml"] = str(tree.resolve())
    controller = params("controller_server")
    controller.update(enable_stamped_cmd_vel=False, odom_topic="/odom")
    controller["progress_checker"].update(
        required_movement_radius=0.15, movement_time_allowance=25.0
    )
    controller["general_goal_checker"].update(xy_goal_tolerance=0.20, yaw_goal_tolerance=0.35)
    controller["FollowPath"] = dict(
        plugin="nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        desired_linear_vel=0.45,
        lookahead_dist=0.45,
        min_lookahead_dist=0.30,
        max_lookahead_dist=0.60,
        lookahead_time=1.2,
        use_velocity_scaled_lookahead_dist=True,
        rotate_to_heading_angular_vel=0.80,
        rotate_to_heading_min_angle=0.35,
        max_angular_accel=2.0,
        use_rotate_to_heading=True,
        use_collision_detection=True,
        max_allowed_time_to_collision_up_to_carrot=1.0,
        use_regulated_linear_velocity_scaling=True,
        use_cost_regulated_linear_velocity_scaling=True,
        regulated_linear_scaling_min_speed=0.10,
        min_approach_linear_velocity=0.07,
        cost_scaling_dist=0.45,
        inflation_cost_scaling_factor=4.0,
    )
    for name in ("global_costmap", "local_costmap"):
        costmap = data[name][name]["ros__parameters"]
        costmap.update(
            footprint_padding=0.01,
            robot_base_frame="base_link",
            always_send_full_costmap=True,
            resolution=0.05,
        )
        costmap["inflation_layer"].update(inflation_radius=0.85, cost_scaling_factor=4.0)
        if name == "global_costmap":
            costmap.pop("footprint", None)

            costmap.update(robot_radius=0.38, track_unknown_space=True, update_frequency=2.0)

            costmap["plugins"] = ["static_layer", "inflation_layer"]
        else:
            costmap.pop("robot_radius", None)
            costmap.update(
                footprint="[[0.31, 0.31], [0.31, -0.31], [-0.31, -0.31], [-0.31, 0.31]]",
                width=4,
                height=4,
                plugins=["obstacle_layer", "inflation_layer"],
            )
            costmap["obstacle_layer"] = deepcopy(
                data["global_costmap"]["global_costmap"]["ros__parameters"]["obstacle_layer"]
            )
    params("planner_server")["GridBased"] = dict(
        plugin="nav2_smac_planner::SmacPlanner2D",
        tolerance=0.45,
        allow_unknown=False,
        cost_travel_multiplier=3.0,
        max_planning_time=2.0,
    )
    params("behavior_server").update(
        enable_stamped_cmd_vel=False,
        max_rotational_vel=0.80,
        min_rotational_vel=0.25,
        rotational_acc_lim=2.0,
    )
    params("velocity_smoother").update(
        enable_stamped_cmd_vel=False,
        max_velocity=[0.45, 0.0, 0.85],
        min_velocity=[-0.12, 0.0, -0.85],
        max_accel=[0.60, 0.0, 2.0],
        max_decel=[-0.80, 0.0, -2.0],
        odom_topic="/odom",
    )
    params("collision_monitor").update(base_frame_id="base_link", enable_stamped_cmd_vel=False)
    params("collision_monitor")["FootprintApproach"].update(min_points=3)
    params("docking_server").update(enable_stamped_cmd_vel=False)

    class ROSParameterDumper(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True

    Path(target).write_text(yaml.dump(data, Dumper=ROSParameterDumper, sort_keys=False))

    launch = (root / "launch/navigation_launch.py").read_text()
    needle = "{'node_names': lifecycle_nodes}"
    assert needle in launch
    launch = launch.replace(needle, needle + ", {'bond_timeout': 20.0}")
    Path(target).with_name("navigation_launch.py").write_text(launch)


if __name__ == "__main__":
    generate(sys.argv[1])
