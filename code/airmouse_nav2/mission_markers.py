from visualization_msgs.msg import Marker, MarkerArray


def build_markers(home, count, goal, mode, stamp, detail="", elapsed=0.0, finished=False):
    x, y = home
    array = MarkerArray()

    def base(i, kind, px, py, z):
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = stamp
        m.ns = "mission"
        m.id = i
        m.type = kind
        m.action = Marker.ADD
        m.pose.position.x = float(px)
        m.pose.position.y = float(py)
        m.pose.position.z = float(z)
        m.pose.orientation.w = 1.0
        m.color.a = 1.0
        array.markers.append(m)
        return m

    green = (0.11, 0.85, 0.26)

    disc = base(0, Marker.CYLINDER, x, y, 0.09)
    disc.scale.x = disc.scale.y = 0.85
    disc.scale.z = 0.12
    disc.color.r, disc.color.g, disc.color.b = green

    def label(i, px, py, size, content, color):
        m = base(i, Marker.TEXT_VIEW_FACING, px, py, 0.9)
        m.scale.z = size
        m.text = content
        m.color.r, m.color.g, m.color.b = color

    label(1, x, y + 0.72, 0.48, "HOME", green)
    label(
        2,
        x + 3.7,
        y - 2.1,
        0.68,
        f"SURVIVORS: {count} / {goal}",
        green if count >= goal else (1.0, 0.72, 0.14),
    )
    state = {
        "explore": "WAITING",
        "search": "SEARCHING",
        "return": "RETURNING HOME",
        "complete": "MISSION COMPLETE",
        "incomplete": "MISSION INCOMPLETE",
        "paused": "PAUSED",
    }.get(mode, mode.upper())
    label(3, x + 3.7, y - 3.0, 0.45, state, green if mode == "complete" else (1.0, 1.0, 1.0))
    label(4, x + 3.7, y - 3.65, 0.32, detail, (1.0, 0.8, 0.45))
    sec = int(elapsed)
    label(
        5,
        x + 10.0,
        y - 2.1,
        0.68,
        f"TIME: {sec // 60:02}:{sec % 60:02}",
        green if finished else (1.0, 1.0, 1.0),
    )
    return array
