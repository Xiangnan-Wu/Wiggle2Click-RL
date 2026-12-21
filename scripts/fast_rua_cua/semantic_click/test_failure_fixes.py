"""Regression tests for Fast-RUA semantic labeling (#2) and out-of-frame compilation (#3)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE / "calibrated", HERE, HERE.parents[2]):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import motion  # noqa: E402
import promote  # noqa: E402
import reverse  # noqa: E402
from primitive_actions import compile_actions  # noqa: E402

R = np.diag([1.0, -1.0, -1.0])
# Linearized mock Jacobian: x -> +1000 px/m in v1.x, y -> +1000 px/m in v1.y (scaled to [0..1000])
J = np.array(
    [
        [1000.0, 0.0, 0.0],
        [0.0, 1000.0, -1000.0],
        [1000.0, 0.0, 0.0],
        [0.0, 1000.0, -1000.0],
    ]
)


def _state(xyz, *, width=0.08, contacts=None, objects=None, goals=None):
    return dict(
        xyz_m=list(xyz),
        width_m=width,
        contacts=dict(contacts or {}),
        objects={k: list(v) for k, v in (objects or {}).items()},
        goals=dict(goals or {}),
    )


def _row(turn, action, before, after, *, success=False, contact_triggered=False):
    return dict(
        turn=turn,
        action=action,
        before=before,
        after=after,
        success=success,
        contact_triggered=contact_triggered,
        slip=False,
    )


def _apply_labels(rows):
    labels = promote.intentions(rows)
    out = []
    for i, r in enumerate(rows):
        kind, body, query = labels.get(i, (None, None, None))
        ev = dict(r, label=dict(kind=kind, body=body, query=query))
        out.append(ev)
    return out


class SemanticLabelingFixes(unittest.TestCase):
    def test_long02_two_step_pregrasp_and_retry_grasp(self):
        goals_off = {"turnon flat_stove_1": False, "on moka_pot_1 flat_stove_1_cook_region": False}
        goals_on = {"turnon flat_stove_1": True, "on moka_pot_1 flat_stove_1_cook_region": False}
        goals_done = {"turnon flat_stove_1": True, "on moka_pot_1 flat_stove_1_cook_region": True}
        objs0 = {"moka_pot_1_main": [0.05, 0.0, 0.98], "flat_stove_1_main": [-0.15, 0.2, 0.90]}
        objs_hi = {"moka_pot_1_main": [0.05, 0.0, 1.08], "flat_stove_1_main": [-0.15, 0.2, 0.90]}
        objs_end = {"moka_pot_1_main": [-0.15, 0.2, 1.00], "flat_stove_1_main": [-0.15, 0.2, 0.90]}

        click = {"action": "click", "view1": [500, 500], "view2": [500, 500]}
        close = {"action": "gripper", "state": "close"}
        open_ = {"action": "gripper", "state": "open"}

        rows = [
            # Turn on stove
            _row(0, click, _state([0, 0, 1.15], objects=objs0, goals=goals_off), _state([-0.2, 0.2, 1.06], objects=objs0, goals=goals_off)),
            _row(1, click, _state([-0.2, 0.2, 1.06], objects=objs0, goals=goals_off), _state([-0.2, 0.2, 0.95], objects=objs0, goals=goals_off)),
            _row(2, close, _state([-0.2, 0.2, 0.95], objects=objs0, goals=goals_off), _state([-0.2, 0.2, 0.95], width=0.025, contacts={"flat_stove_1_button": ["left", "right"]}, objects=objs0, goals=goals_off)),
            _row(3, {"action": "rotate", "angle_deg": 60.0}, _state([-0.2, 0.2, 0.95], width=0.025, contacts={"flat_stove_1_button": ["left", "right"]}, objects=objs0, goals=goals_off), _state([-0.2, 0.2, 0.95], width=0.025, contacts={"flat_stove_1_button": ["left", "right"]}, objects=objs0, goals=goals_on)),
            _row(4, open_, _state([-0.2, 0.2, 0.95], width=0.025, contacts={"flat_stove_1_button": ["left", "right"]}, objects=objs0, goals=goals_on), _state([-0.2, 0.2, 0.95], width=0.08, objects=objs0, goals=goals_on)),
            # Pure vertical retreat above stove
            _row(5, click, _state([-0.2, 0.2, 0.95], objects=objs0, goals=goals_on), _state([-0.2, 0.2, 1.13], objects=objs0, goals=goals_on)),
            # Traverse above moka pot, descend, first grasp attempt + reopen
            _row(6, click, _state([-0.2, 0.2, 1.13], objects=objs0, goals=goals_on), _state([0.05, 0.0, 1.15], objects=objs0, goals=goals_on)),
            _row(7, click, _state([0.05, 0.0, 1.15], objects=objs0, goals=goals_on), _state([0.06, 0.0, 1.045], objects=objs0, goals=goals_on)),
            _row(8, close, _state([0.06, 0.0, 1.045], objects=objs0, goals=goals_on), _state([0.06, 0.0, 1.045], width=0.013, contacts={"moka_pot_1_main": ["left", "right"]}, objects=objs0, goals=goals_on)),
            _row(9, open_, _state([0.06, 0.0, 1.045], width=0.013, contacts={"moka_pot_1_main": ["left", "right"]}, objects=objs0, goals=goals_on), _state([0.06, 0.0, 1.045], width=0.08, objects=objs0, goals=goals_on)),
            # Re-approach (same-height fine alignment -5mm) and final pickup
            _row(10, click, _state([0.06, 0.0, 1.045], objects=objs0, goals=goals_on), _state([0.048, 0.0, 1.043], objects=objs0, goals=goals_on)),
            _row(11, click, _state([0.048, 0.0, 1.043], objects=objs0, goals=goals_on), _state([0.036, 0.0, 1.048], objects=objs0, goals=goals_on)),
            _row(12, close, _state([0.036, 0.0, 1.048], objects=objs0, goals=goals_on), _state([0.036, 0.0, 1.048], width=0.013, contacts={"moka_pot_1_main": ["left", "right"]}, objects=objs0, goals=goals_on)),
            _row(13, click, _state([0.036, 0.0, 1.048], width=0.013, contacts={"moka_pot_1_main": ["left", "right"]}, objects=objs0, goals=goals_on), _state([0.036, 0.0, 1.14], width=0.013, contacts={"moka_pot_1_main": ["left", "right"]}, objects=objs_hi, goals=goals_on)),
            _row(14, click, _state([0.036, 0.0, 1.14], width=0.013, contacts={"moka_pot_1_main": ["left", "right"]}, objects=objs_hi, goals=goals_on), _state([-0.15, 0.2, 1.14], width=0.013, contacts={"moka_pot_1_main": ["left", "right"]}, objects=objs_hi, goals=goals_on)),
            _row(15, click, _state([-0.15, 0.2, 1.14], width=0.013, contacts={"moka_pot_1_main": ["left", "right"]}, objects=objs_hi, goals=goals_on), _state([-0.15, 0.2, 1.06], width=0.013, contacts={"moka_pot_1_main": ["left", "right"]}, objects=objs_end, goals=goals_done), success=True),
        ]
        events = _apply_labels(rows)
        # Every single click must get a valid grounder_mode without raising ValueError.
        modes = {ev["turn"]: reverse.mode(ev, events[i - 1] if i else None) for i, ev in enumerate(events) if ev["action"]["action"] == "click"}
        self.assertEqual(modes[5], "air")
        self.assertEqual(modes[6], "air")
        self.assertEqual(modes[7], "object")  # earlier grasp before retry close
        self.assertEqual(modes[10], "air")    # same-height approach before fine align
        self.assertEqual(modes[11], "object") # final grasp
        self.assertEqual(modes[14], "air")    # carry over stove
        self.assertEqual(modes[15], "object") # place on stove

    def test_long05_multi_waypoint_carry(self):
        goals0 = {"in black_book_1 desk_caddy_1_back_contain_region": False}
        goals1 = {"in black_book_1 desk_caddy_1_back_contain_region": True}
        objs0 = {"black_book_1_main": [-0.2, 0.15, 0.90], "desk_caddy_1_main": [-0.4, -0.15, 0.89]}
        objs_hi = {"black_book_1_main": [-0.2, 0.15, 1.10], "desk_caddy_1_main": [-0.4, -0.15, 0.89]}
        objs_end = {"black_book_1_main": [-0.4, -0.15, 1.01], "desk_caddy_1_main": [-0.4, -0.15, 0.89]}
        click = {"action": "click", "view1": [500, 500], "view2": [500, 500]}
        close = {"action": "gripper", "state": "close"}
        held = {"black_book_1_main": ["left", "right"]}
        rows = [
            _row(0, click, _state([-0.3, 0.0, 1.17], objects=objs0, goals=goals0), _state([-0.2, 0.15, 1.12], objects=objs0, goals=goals0)),
            _row(1, click, _state([-0.2, 0.15, 1.12], objects=objs0, goals=goals0), _state([-0.2, 0.15, 0.99], objects=objs0, goals=goals0)),
            _row(2, close, _state([-0.2, 0.15, 0.99], objects=objs0, goals=goals0), _state([-0.2, 0.15, 0.99], width=0.029, contacts=held, objects=objs0, goals=goals0)),
            _row(3, click, _state([-0.2, 0.15, 0.99], width=0.029, contacts=held, objects=objs0, goals=goals0), _state([-0.2, 0.15, 1.21], width=0.029, contacts=held, objects=objs_hi, goals=goals0)),
            # Carry waypoint #2 (36cm horizontal + 6cm up -> carry[-3], previously unassigned!)
            _row(4, click, _state([-0.2, 0.15, 1.21], width=0.029, contacts=held, objects=objs_hi, goals=goals0), _state([-0.41, -0.15, 1.27], width=0.029, contacts=held, objects=objs_hi, goals=goals0)),
            # Carry waypoint #3 (intermediate lower -> carry[-2])
            _row(5, click, _state([-0.41, -0.15, 1.27], width=0.029, contacts=held, objects=objs_hi, goals=goals0), _state([-0.39, -0.15, 1.16], width=0.029, contacts=held, objects=objs_hi, goals=goals0)),
            # Final place -> carry[-1]
            _row(6, click, _state([-0.39, -0.15, 1.16], width=0.029, contacts=held, objects=objs_hi, goals=goals0), _state([-0.40, -0.15, 1.13], width=0.029, contacts=held, objects=objs_end, goals=goals1), success=True),
        ]
        events = _apply_labels(rows)
        self.assertEqual(events[4]["label"]["kind"], "air")
        self.assertEqual(events[4]["label"]["body"], "desk_caddy_1_main")
        for i, ev in enumerate(events):
            if ev["action"]["action"] == "click":
                self.assertIn(reverse.mode(ev, events[i - 1] if i else None), ("air", "object"))

    def test_goal05_plate_grip_and_carry_and_visibility_support(self):
        goals0 = {"on plate_1 main_table_stove_front_region": False}
        goals1 = {"on plate_1 main_table_stove_front_region": True}
        objs = {"plate_1_main": [0.05, 0.04, 0.90], "flat_stove_1_main": [-0.04, 0.25, 0.90]}
        click = {"action": "click", "view1": [500, 500], "view2": [500, 500]}
        close = {"action": "gripper", "state": "close"}
        held = {"plate_1_main": ["left", "right"]}
        rows = [
            _row(0, click, _state([0.0, 0.0, 1.10], objects=objs, goals=goals0), _state([0.05, 0.04, 1.03], objects=objs, goals=goals0)),
            _row(1, click, _state([0.05, 0.04, 1.03], objects=objs, goals=goals0), _state([0.055, 0.04, 0.922], objects=objs, goals=goals0)),
            _row(2, close, _state([0.055, 0.04, 0.922], objects=objs, goals=goals0), _state([0.055, 0.04, 0.922], width=0.013, contacts=held, objects=objs, goals=goals0)),
            _row(3, click, _state([0.055, 0.04, 0.922], width=0.013, contacts=held, objects=objs, goals=goals0), _state([0.055, 0.043, 1.011], width=0.005, contacts=held, objects=objs, goals=goals0)),
            _row(4, click, _state([0.055, 0.043, 1.011], width=0.005, contacts=held, objects=objs, goals=goals0), _state([-0.043, 0.194, 1.044], width=0.001, contacts={}, objects=objs, goals=goals1), success=True),
        ]
        events = _apply_labels(rows)
        self.assertEqual(events[1]["label"]["kind"], "push")
        self.assertEqual(events[3]["label"]["kind"], "air")
        self.assertEqual(events[4]["label"]["kind"], "air")
        self.assertEqual(events[4]["label"]["body"], "flat_stove_1_main")
        # Must pass visibility check via PLACEMENT_SUPPORT -> flat_stove_1_burner
        view = {"visible": {"flat_stove_1_burner": {"pixels": 500, "nearest_px": 120.0}}}
        self.assertTrue(promote.visible_in_view((events[4]["label"]["kind"], events[4]["label"]["body"], events[4]["label"]["query"]), view))
        self.assertEqual(reverse.mode(events[4], events[3]), "air")

    def test_long04_left_plate_carry_and_drag_staging(self):
        goals0 = {"on porcelain_mug_1 plate_1": False, "on white_yellow_mug_1 plate_2": False}
        goals1 = {"on porcelain_mug_1 plate_1": True, "on white_yellow_mug_1 plate_2": False}
        goals2 = {"on porcelain_mug_1 plate_1": True, "on white_yellow_mug_1 plate_2": True}
        objs0 = {
            "porcelain_mug_1_main": [-0.09, -0.21, 0.44],
            "white_yellow_mug_1_main": [0.0, 0.20, 0.44],
            "plate_1_main": [0.0, -0.32, 0.44],
            "plate_2_main": [0.0, 0.31, 0.44],
        }
        objs_hi1 = dict(objs0, porcelain_mug_1_main=[-0.09, -0.21, 0.56])
        objs_hi2 = dict(objs0, white_yellow_mug_1_main=[0.0, 0.20, 0.56])
        click = {"action": "click", "view1": [200, 400], "view2": [450, 450]}
        close = {"action": "gripper", "state": "close"}
        open_ = {"action": "gripper", "state": "open"}
        drag = {"action": "drag", "start_target": "current", "direction_v1": [-1, 0], "distance_cm": 12}
        h1 = {"porcelain_mug_1_main": ["left", "right"]}
        h2 = {"white_yellow_mug_1_main": ["left", "right"]}
        rows = [
            _row(0, click, _state([0, 0, 0.65], objects=objs0, goals=goals0), _state([-0.09, -0.21, 0.53], objects=objs0, goals=goals0)),
            _row(1, close, _state([-0.09, -0.21, 0.53], objects=objs0, goals=goals0), _state([-0.09, -0.21, 0.53], width=0.03, contacts=h1, objects=objs0, goals=goals0)),
            _row(2, click, _state([-0.09, -0.21, 0.53], width=0.03, contacts=h1, objects=objs0, goals=goals0), _state([-0.09, -0.21, 0.65], width=0.03, contacts=h1, objects=objs_hi1, goals=goals0)),
            # Staging click inside frame at placement height, followed by drag onto left plate
            _row(3, click, _state([-0.09, -0.21, 0.65], width=0.03, contacts=h1, objects=objs_hi1, goals=goals0), _state([-0.01, -0.22, 0.53], width=0.03, contacts=h1, objects=objs_hi1, goals=goals0)),
            _row(4, drag, _state([-0.01, -0.22, 0.53], width=0.03, contacts=h1, objects=objs_hi1, goals=goals0), _state([-0.01, -0.32, 0.53], width=0.03, contacts=h1, objects=objs_hi1, goals=goals0)),
            _row(5, open_, _state([-0.01, -0.32, 0.53], width=0.03, contacts=h1, objects=objs_hi1, goals=goals0), _state([-0.01, -0.32, 0.53], width=0.08, objects=objs0, goals=goals1)),
            # Second mug onto right plate
            _row(6, click, _state([-0.01, -0.32, 0.53], objects=objs0, goals=goals1), _state([0.0, 0.20, 0.65], objects=objs0, goals=goals1)),
            _row(7, click, _state([0.0, 0.20, 0.65], objects=objs0, goals=goals1), _state([0.0, 0.20, 0.53], objects=objs0, goals=goals1)),
            _row(8, close, _state([0.0, 0.20, 0.53], objects=objs0, goals=goals1), _state([0.0, 0.20, 0.53], width=0.03, contacts=h2, objects=objs0, goals=goals1)),
            _row(9, click, _state([0.0, 0.20, 0.53], width=0.03, contacts=h2, objects=objs0, goals=goals1), _state([0.0, 0.20, 0.65], width=0.03, contacts=h2, objects=objs_hi2, goals=goals1)),
            _row(10, click, _state([0.0, 0.20, 0.65], width=0.03, contacts=h2, objects=objs_hi2, goals=goals1), _state([0.0, 0.31, 0.65], width=0.03, contacts=h2, objects=objs_hi2, goals=goals1)),
            _row(11, click, _state([0.0, 0.31, 0.65], width=0.03, contacts=h2, objects=objs_hi2, goals=goals1), _state([0.0, 0.31, 0.53], width=0.03, contacts=h2, objects=objs_hi2, goals=goals2), success=True),
        ]
        events = _apply_labels(rows)
        # Staging click before drag should be "air" beside the left plate, not "place"
        self.assertEqual(events[3]["label"]["kind"], "air")
        self.assertIn("left plate", events[3]["label"]["query"])
        # Second mug's hover (turn 10) must be labeled air above right plate
        self.assertEqual(events[10]["label"]["kind"], "air")
        self.assertEqual(events[11]["label"]["kind"], "place")

    def test_reverse_mode_24mm_retreat(self):
        ev = dict(
            turn=15,
            action={"action": "click", "view1": [966, 476], "view2": [380, 600]},
            label={"kind": None, "body": None, "query": None},
            before=_state([0.0, 0.26, 0.54], width=0.078),
            after=_state([0.01, 0.26, 0.564], width=0.079),
            contact_triggered=False,
        )
        self.assertEqual(reverse.mode(ev, None), "air")

    def test_motion_splits_contradictory_gripper_pulses(self):
        def step(x, g):
            m = np.eye(4)
            m[:3, 3] = [x, 0.0, 0.5]
            return {"op": "goto", "site": m, "action": [0, 0, 0, 0, 0, 0, g]}

        prev = step(0.0, -1.0)
        block = [step(0.05, -1.0), step(0.10, -1.0), step(0.12, 1.0), step(0.15, 1.0)]
        out = list(motion.waypoints(prev, block))
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0][2], "open")
        self.assertEqual(out[1][2], "close")


class OutOfFrameCompilationFixes(unittest.TestCase):
    def _wp(self, x, y, z, op="goto"):
        m = np.eye(4)
        m[:3, :3] = R
        m[:3, 3] = [x, y, z]
        return {"site": m, "op": op}

    def _project_factory(self):
        # View 1: x1 = 500 + 1000 * x, y1 = 500 - 1000 * (z - 0.5)
        # So x = -0.60 -> x1 = -100 (out of frame left!); x >= -0.48 -> x1 >= 20 (in frame!)
        def proj(pool, xyz):
            x, y, z = xyz
            x1 = round(500.0 + 1000.0 * x)
            y1 = round(500.0 - 1000.0 * (z - 0.5))
            x2 = round(500.0 + 500.0 * y)
            y2 = round(500.0 - 500.0 * (z - 0.5))
            mid = np.array([[x1, y1], [x2, y2]], dtype=float)
            if mid.min() < 0 or mid.max() > 1000:
                raise ValueError(f"midpoint out of frame {mid.tolist()}")
            return mid.astype(int).tolist()

        return proj

    def test_horizontal_oof_uses_direct_drag(self):
        cur = np.array([-0.40, 0.0, 0.65])
        goal = np.array([-0.60, 0.0, 0.65])  # x1 = -100 (OOF!), dz = 0, xy_dist = 20cm
        pool = SimpleNamespace(_adapter=None, _agent=SimpleNamespace(J=J))
        parts = [(self._wp(*cur), self._wp(*goal), None)]
        actions = []

        def apply(row, cmd, text, pair=None):
            actions.append((cmd, pair))

        with patch.dict("sys.modules", physical=SimpleNamespace(fingertip_target=self._project_factory())):
            compile_actions(pool, parts, lambda _: (cur.copy(), R), apply, lambda: False, tilt_deg=12, shift_mm=0)
        self.assertEqual(len(actions), 1)
        cmd, pair = actions[0]
        self.assertEqual(cmd["action"], "drag")
        self.assertEqual(cmd["direction_v1"], [-1, 0])
        self.assertEqual(cmd["distance_cm"], 20)
        self.assertIsNone(pair)

    def test_diagonal_oof_uses_inframe_stage_click_then_drag(self):
        # Start high & right, move diagonally DOWN and OUT OF FRAME to [-0.56, 0.0, 0.50] (x1 = -60, dz = -15cm)
        pos = np.array([-0.35, 0.0, 0.65])
        goal = np.array([-0.56, 0.0, 0.50])
        pool = SimpleNamespace(_adapter=None, _agent=SimpleNamespace(J=J))
        parts = [(self._wp(*pos), self._wp(*goal), None)]
        actions = []

        def apply(row, cmd, text, pair=None):
            nonlocal pos
            actions.append((cmd, pair))
            if cmd["action"] == "click":
                # Update simulated pos from pair[0] using inverse of mock projection
                x1, y1 = pair[0]
                pos = np.array([(x1 - 500.0) / 1000.0, 0.0, 0.5 - (y1 - 500.0) / 1000.0])

        with patch.dict("sys.modules", physical=SimpleNamespace(fingertip_target=self._project_factory())):
            compile_actions(pool, parts, lambda _: (pos.copy(), R), apply, lambda: False, tilt_deg=12, shift_mm=0)
        self.assertEqual(len(actions), 2)
        click_cmd, pair = actions[0]
        drag_cmd, drag_pair = actions[1]
        self.assertEqual(click_cmd["action"], "click")
        self.assertTrue(all(15 <= c <= 985 for pt in pair for c in pt))
        self.assertEqual(drag_cmd["action"], "drag")
        self.assertEqual(drag_cmd["direction_v1"], [-1, 0])
        self.assertGreaterEqual(drag_cmd["distance_cm"], 5)
        self.assertLessEqual(drag_cmd["distance_cm"], 35)
        self.assertIsNone(drag_pair)

    def test_vertical_top_edge_apex_trimmed_when_non_terminal(self):
        # Lifting straight up slightly over top edge: z=1.01 -> y1 = -10 (OOF by 10!), followed by horizontal goto
        pos = np.array([0.0, 0.0, 0.80])
        apex = np.array([0.0, 0.0, 1.01])
        nxt = np.array([0.1, 0.0, 0.95])
        pool = SimpleNamespace(_adapter=None, _agent=SimpleNamespace(J=J))
        parts = [
            (self._wp(*pos), self._wp(*apex), None),
            (self._wp(*apex), self._wp(*nxt), None),
        ]
        actions = []

        def apply(row, cmd, text, pair=None):
            actions.append((cmd, pair))

        with patch.dict("sys.modules", physical=SimpleNamespace(fingertip_target=self._project_factory())):
            compile_actions(pool, parts, lambda _: (pos.copy(), R), apply, lambda: False, tilt_deg=12, shift_mm=0)
        self.assertEqual(len(actions), 2)
        self.assertEqual(actions[0][0]["action"], "click")
        self.assertTrue(all(15 <= c <= 985 for pt in actions[0][1] for c in pt))


if __name__ == "__main__":
    unittest.main()
