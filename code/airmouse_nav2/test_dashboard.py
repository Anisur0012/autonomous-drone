import json
import unittest
import urllib.error
import urllib.request
from test_rescue_paths import real
from dashboard import Store, serve


def store():
    g, o, r, s = real()
    st = Store()
    st.set_map(g, o, r)
    st.set_mission(
        dict(
            status="complete",
            phase="terminal",
            detail="All survivors confirmed; home reached",
            elapsed_sim_seconds=1027.05,
            goal=6,
            detections=s,
        )
    )
    st.set_pose(0, 0.2, 0.0)
    return st


class DashboardTests(unittest.TestCase):
    def test_serves_live_state_map_and_page(self):
        st = store()
        self.assertTrue(st.replan())
        self.assertFalse(st.replan(), "no needless recomputation")
        srv = serve(st, 0)
        u = f"http://127.0.0.1:{srv.server_port}"
        s = json.load(urllib.request.urlopen(u + "/state.json"))
        self.assertEqual([v["box"] for v in s["survivors"]], ["H9", "B8", "D13", "M4", "I4", "M12"])
        self.assertEqual(len(s["rescue"]["tour"]["order"]), 6)
        self.assertEqual(urllib.request.urlopen(u + "/map.png").read()[:4], b"\x89PNG")
        self.assertIn(b"AirMouse", urllib.request.urlopen(u + "/").read())
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(u + "/../configure.py")
        e.exception.close()
        srv.shutdown()
        srv.server_close()

    def test_report_is_self_contained(self):
        st = store()
        st.replan()
        h = st.report()
        self.assertIn("data:image/png;base64", h)
        self.assertNotIn("/*SNAPSHOT*/null", h)
        self.assertNotIn("http://", h)
        self.assertNotIn("https://", h)


if __name__ == "__main__":
    import time

    st = store()
    st.replan()
    serve(st, 8771)
    print("demo on 8771", flush=True)
    time.sleep(1200)
