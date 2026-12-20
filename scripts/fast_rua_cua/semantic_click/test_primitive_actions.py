"""Unit tests for semantic action schema and direction/motion gates."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from primitive_actions import (
    adapter,
    compile_actions,
    contact_run,
    next_tilt,
    wrist_direction,
    yaw_command,
)
from scipy.spatial.transform import Rotation

R = np.diag([1.0, -1.0, -1.0])
J = np.array([[1.0, 0.0, 0.0], [0.0, 0.3, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, -1.0]])


def waypoint(x, y=0, z=0, op="goto"):
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = [x, y, z]
    return {"site": m, "op": op}


def merge(points, **options):
    parts = [(p, q, None) for p, q in zip(points, points[1:])]
    return contact_run(parts, 0, np.zeros(3), R, J, **dict({"closed": True, "lifted": False}, **options))


class PrimitiveChecks(unittest.TestCase):
    def test_schema(self):
        for mode in ("object", "air"):
            a = dict(action="click", target="the handle", grounder_mode=mode)
            self.assertEqual(adapter(a)["grounder_mode"], "point_2d")
            self.assertEqual(a["grounder_mode"], mode)
        drag = dict(action="drag", start_target="current", direction_v1=[1, 0], distance_cm=17)
        for a in (
            drag,
            dict(action="rotate", angle_deg=22),
            dict(action="rotate", wrist_direction_v1=[0, -1]),
            dict(action="rotate", wrist_direction_v2=[1, 0]),
            dict(action="done"),
            dict(action="gripper", state="close"),
        ):
            self.assertEqual(adapter(a), a)
        for a in (
            dict(drag, distance_cm=16.7),
            dict(drag, distance_cm=36),
            dict(drag, distance_cm=4),
            dict(drag, start_target="box"),
            dict(drag, direction_v1=[0, 0]),
            dict(drag, direction_v1=[300, 500]),
            dict(action="rotate", angle_deg=15, wrist_direction_v1=[1, 0]),
            dict(action="rotate", end_view1=[1, 0]),
            dict(action="rotate", wrist_direction_v2=[1, 0], wrist_direction_v1=[0, -1]),
            dict(action="rotate", wrist_direction_v2=[1, 0], angle_deg=0),
            dict(action="rotate", wrist_direction_v2=[20, 60]),
            dict(action="rotate", angle_deg=float("nan")),
            dict(action="click", air_target="above"),
            dict(action="click", target="a", grounder_mode="object", view1=[0, 0]),
            dict(action="done", target="x"),
        ):
            with self.assertRaises(ValueError):
                adapter(a)

    def test_orientation(self):
        self.assertEqual(wrist_direction(J, R), [0, -1])
        horizontal = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])
        self.assertEqual(wrist_direction(J, horizontal), [1, 0])
        yaw90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertIsNone(yaw_command(horizontal, yaw90 @ horizontal))
        self.assertEqual(yaw_command(R, yaw90 @ R)["angle_deg"], 90)

    def test_tilt_choice(self):
        j = J.copy()
        j[2:] = [[0, 1, 0], [0.3, 0, -1]]
        for axis, view in [([0, 1, 0], 1), ([-1, 0, 0], 2)]:
            goal = Rotation.from_rotvec(np.array(axis) * np.pi / 2).as_matrix() @ R
            self.assertEqual(
                next_tilt(j, R, goal, [1, 2], 12),
                (view, {"action": "rotate", f"wrist_direction_v{view}": [1, 0]}),
            )
            self.assertIsNone(next_tilt(j, goal, goal, [1, 2], 12))

    def test_compile_rechecks_pose_between_views(self):
        from wiggle2click.wrist import WristPlane

        j = J.copy()
        j[2:] = [[0, 1, 0], [0.3, 0, -1]]
        pool = SimpleNamespace(_adapter=None, _agent=SimpleNamespace(J=j))
        row = waypoint(0)
        goal = Rotation.from_euler("xy", [-37, 37], degrees=True).as_matrix() @ R
        row["site"][:3, :3] = goal
        parts = [(waypoint(0), row, None)]
        for settle, expected_views in [(False, [2, 1]), (True, [2])]:
            current = R
            views = []

            def apply(row, cmd, text):
                nonlocal current
                self.assertEqual(len(cmd), 2)
                view = 2 if "wrist_direction_v2" in cmd else 1
                views.append(view)
                direction = cmd[f"wrist_direction_v{view}"]
                rv, _ = WristPlane.from_view(j, view).turn(-current[:, 2], direction)
                current = goal if settle else Rotation.from_rotvec(rv).as_matrix() @ current

            with patch.dict("sys.modules", physical=SimpleNamespace(fingertip_target=None)):
                compile_actions(
                    pool,
                    parts,
                    lambda _: (np.zeros(3), current),
                    apply,
                    lambda: False,
                    tilt_deg=12,
                    shift_mm=0,
                )
            self.assertEqual(views, expected_views)
            self.assertGreater(current[:, 2] @ goal[:, 2], np.cos(np.deg2rad(12)))

    def test_release_uses_only_demonstrated_clearance(self):
        pool = SimpleNamespace(_adapter=None, _agent=SimpleNamespace(J=J))
        grip = waypoint(0, op="gripper")
        for z in (None, 0.04, 0.145):
            parts = [(grip, grip, "close"), (grip, grip, "open")]
            if z is not None:
                parts.append((grip, waypoint(0, z=z), None))
            actions = []

            def project(pool, xyz):
                np.testing.assert_allclose(xyz, [0, 0, z], atol=1e-8)
                return [[100, 200], [300, 400]]

            def apply(row, cmd, text, pair=None):
                actions.append((cmd, pair))

            with patch.dict("sys.modules", physical=SimpleNamespace(fingertip_target=project)):
                compile_actions(
                    pool, parts, lambda _: (np.zeros(3), R), apply, lambda: False, tilt_deg=12, shift_mm=0
                )
            self.assertEqual(
                actions[:2], [({"action": "gripper", "state": s}, None) for s in ("close", "open")]
            )
            self.assertEqual(len(actions), 2 if z is None else 3)
            if z is not None:
                self.assertEqual(actions[-1][0]["action"], "click")
                self.assertEqual(actions[-1][1], [[100, 200], [300, 400]])

    def test_contact_only(self):
        p = [waypoint(x) for x in [0, 0.03, 0.07, 0.14]]
        self.assertEqual(
            merge(p), (2, dict(action="drag", start_target="current", direction_v1=[1, 0], distance_cm=17))
        )
        self.assertIsNone(merge(p, lifted=True))
        self.assertIsNone(merge(p, closed=False))
        self.assertIsNone(merge(p[:2]))
        for bad in (
            waypoint(0.10, op="wait"),
            waypoint(0.11, op="arc"),
            waypoint(0.12, z=0.04),
            waypoint(-0.05),
        ):
            self.assertIsNone(merge(p[:2] + [bad]))
        self.assertEqual(merge(p + [waypoint(0.12, 0.07)])[0], 2)
        self.assertEqual(merge([waypoint(0), waypoint(0.4)])[1]["distance_cm"], 35)


if __name__ == "__main__":
    unittest.main()
