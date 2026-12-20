"""Single-view tilt has exactly one rotational degree of freedom per turn."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.envs.synthetic import SyntheticTabletopEnv, TabletopConfig
from wiggle2click.tracker import GroundTruthNoisyTracker
from wiggle2click.types import GUICommand
from wiggle2click.vlm import ScriptedNoisyGUIAgent, parse_gui_command
from wiggle2click.wrist import WristPlane

J = np.array([[1., 0., 0.], [0., .3, -1.], [0., 1., 0.], [.5, 0., -1.]])


@pytest.mark.parametrize("extra", [
    {"wrist_direction_v1": [0, -1]}, {"wrist_dir_v1": [0, -1]},
    {"angle_deg": 30}, {"target": "drawer"}, {"finger_direction_v1": [1, 0]},
    {"end_view1": [30, 40], "end_view2": [50, 60]},
])
def test_conflicting_rotate_fields_rejected(extra):
    with pytest.raises(ValueError):
        parse_gui_command(json.dumps(dict(action="rotate", wrist_direction_v2=[1, 0], **extra)))


@pytest.mark.parametrize("value", [[0, 0], [True, 0], [1], [0, float("inf")], [0, float("nan")], None])
def test_reject_invalid_direction(value):
    with pytest.raises(ValueError):
        parse_gui_command(json.dumps(dict(action="rotate", wrist_direction_v2=value)))


def test_view_selection_and_85_degree_cap():
    for view in (1, 2):
        j = J.copy()
        j[2 * (2 - view):2 * (3 - view)] = np.nan
        plane = WristPlane.from_view(j, view)
        w = np.array([.4, .3, np.sqrt(.75)])
        normal = np.eye(3)[2 - view]
        rv, target = plane.turn(w, [1, 0])
        assert np.linalg.norm(rv) > 0.1
        assert target[2] == pytest.approx(np.cos(np.deg2rad(85)))
        assert target @ normal == pytest.approx(w @ normal)
        np.testing.assert_allclose(Rotation.from_rotvec(rv).apply(w), target, atol=1e-9)
        np.testing.assert_allclose(plane.turn(target, plane.direction(target))[0], 0, atol=1e-9)
    with pytest.raises(ValueError):
        WristPlane.from_view(np.zeros_like(J), 2)


def test_serial_tilts_send_only_selected_axis_and_no_yaw():
    env = SyntheticTabletopEnv(TabletopConfig(seed=61))
    env.reset(ee_pos=np.array([0., 0., .22]))
    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, [], seed=61),
        tracker=GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.),
        config=WiggleToClickConfig(dof=4, mode="fingertips", enable_self_discovery=False),
    )
    agent.initialize(env)
    move = env.move_delta
    sent = []

    def record(delta):
        sent.append(delta.copy())
        fb = move(delta)
        fb.applied_delta = delta.copy()
        return fb

    env.move_delta = record
    agent.prober.probe_translation = lambda *_: (agent.J, agent.state)
    agent.J = J
    for view, direction, expected in [
        (1, [.6, -.8], [.6, 0., .8]),
        (2, [-.6, -.8], [.6, -.48, .64]),
        (2, [0., -1.], [.6, 0., .8]),
        (1, [1., 0.], [np.sin(np.deg2rad(85)), 0., np.cos(np.deg2rad(85))]),
    ]:
        sent.clear()
        cmd = parse_gui_command(json.dumps({"action": "rotate", f"wrist_direction_v{view}": direction}))
        agent.execute_command(env, cmd, env.read_cameras())
        assert cmd.grounding_info["wrist_view"] == view
        assert cmd.grounding_info["yaw_align_deg"] == 0
        assert sent and all(len(step) == 6 and np.flatnonzero(step).tolist() == [5 - view] for step in sent)
        np.testing.assert_allclose(agent._wrist_axis_3d, expected, atol=1e-7)
    sent.clear()
    with pytest.raises(ValueError):
        agent.execute_command(env, GUICommand(action="rotate", wrist_direction_v1=[1, 0],
                                              wrist_direction_v2=[0, -1]), env.read_cameras())
    assert not sent


def test_libero_tilt_substeps_hold_the_same_origin():
    from types import SimpleNamespace
    from wiggle2click.envs.libero_env import LiberoEnvAdapter

    p = np.array([.2, .3, .9])
    start = p.copy()
    adapter = SimpleNamespace(_ee_pos=lambda: p, _ee_rotmat=lambda: np.eye(3),
                              move_delta=lambda delta: p + delta[:3])
    step = LiberoEnvAdapter.pinned_wrist_stepper(adapter)
    delta = np.array([0., 0., 0., 0., -.04, 0.])
    for _ in range(4):
        p += [.0008, -.0004, -.0003]
        np.testing.assert_allclose(step(delta), start)
        np.testing.assert_array_equal(delta[:3], 0)
