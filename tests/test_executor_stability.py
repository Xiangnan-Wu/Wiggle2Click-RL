"""Offline invariants; no model, rendering, robot state or training required."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from wiggle2click import execution as ex
from wiggle2click.discovery import _finger_labels, _ordered
from wiggle2click.geometry import ActiveJacobianProber
from wiggle2click.servo import BroydenServoConfig, WeightedBroydenServo
from wiggle2click.types import TrackingState

J = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0., 1., 0.]])


def frame(x=0., vis=(1., 1.)):
    return TrackingState(np.array([x, 0., x, 0.]), np.repeat(vis, 2))


class Scene:
    def __init__(self, states, contact=False):
        self.states, self.contact = states, contact
        self.reads = self.moves = 0

    def read_cameras(self):
        self.reads += 1
        return self.states[min(self.reads-1, len(self.states)-1)]

    def update(self, obs):
        return obs

    def move_delta(self, dx):
        self.moves += 1
        return SimpleNamespace(applied_delta=dx, contact_triggered=self.contact, contact_force_norm=0.)


def servo(scene, zero=None, plateau=0, stop=True, legacy=False):
    ctrl = WeightedBroydenServo(3, config=BroydenServoConfig(
        max_servo_steps=60, plateau_window=plateau, max_reprobes_per_cmd=0))
    ctrl.legacy_feedback = legacy
    ctrl.compute_control_step = lambda *a, **kw: np.zeros(3) if scene.moves == zero else np.ones(3) * .001
    token = ex.current.set(ex.new_trace(scene.states[0]))
    try:
        out = ctrl.servo_to_target(scene, scene, J, np.zeros(4), True, stop)[-1]
        assert out.steps_taken == scene.moves == out.diagnostics["moves"]
        json.dumps(out.diagnostics, allow_nan=False)
        return out
    finally:
        ex.current.reset(token)


@pytest.mark.parametrize("reason,moves,iters", [
    ("zero_command", 0, 1), ("zero_command", 3, 4), ("converged", 1, 2),
    ("plateau", 3, 4), ("contact_triggered", 1, 1), ("tracking_lost", 0, 1),
    ("drag_stall", 6, 6), ("max_steps", 60, 60)])
def test_budget(reason, moves, iters):
    states = {"converged": [frame(5), frame()], "tracking_lost": [frame(10, (0., 0.))]}
    s = Scene(states.get(reason, [frame(6)]), reason in ("contact_triggered", "drag_stall"))
    out = servo(s, moves if reason in ("zero_command", "tracking_lost") else None,
                3 if reason == "plateau" else 0, reason != "drag_stall")
    assert (out.exit_reason, out.steps_taken, out.iterations) == (reason, moves, iters)
    assert ("Finished 60" in out.message) == (reason == "max_steps")
    print(reason, "iterations", out.iterations, "steps", out.steps_taken, "calls", s.moves)


def test_feedback_compatibility():
    out = servo(Scene([frame(10)]), zero=0, legacy=True)
    assert out.message.startswith("Finished 60") and out.steps_taken == 0


@pytest.mark.parametrize("recovered", [True, False])
def test_occlusion(monkeypatch, recovered):
    blind = frame(0., (0., 1.))
    blind.pixels[0] = 149.
    previous = servo(Scene([blind]), legacy=True)
    monkeypatch.setenv("WIGGLE_VERIFY_CONVERGENCE", "1")
    s = Scene([blind, frame() if recovered else blind])
    result = servo(s, legacy=True)
    assert previous.converged and previous.message == result.message
    assert bool(result.converged) == recovered and s.reads == 2 and s.moves == 0
    assert result.exit_reason == ("converged" if recovered else "low_confidence")
    assert result.diagnostics["initial"]["pixel_errors"] == [149., 0.]
    assert result.diagnostics["initial"]["rank"] == 2


def test_vary_rng(monkeypatch):
    monkeypatch.setenv("WIGGLE_DETERMINISTIC_REANCHOR", "1")
    features = np.float32([[0., 1.], [.1, 1.1], [12., 1.], [12., 1.1]])
    args = ((cv2.TERM_CRITERIA_MAX_ITER, 30, .01), 5)
    found = set()
    for i in range(40):
        cv2.setRNGSeed(i)
        cv2.randu(np.empty((i+1, 2), np.float32), 0, 1)
        found.add(tuple(_finger_labels(features, *args)))
    assert len(found) == 1
    assert _finger_labels(np.zeros_like(features), *args) is None
    assert _finger_labels(features[:1], *args) is None
    for x in (-.01, .01):
        assert _ordered([(x, 8), (0, -1)])[0, 1] == -1


def observations(sign=1.):
    return [(frame(), TrackingState(sign * J @ x, np.ones(4)), x, np.ones(4, bool))
            for x in np.eye(3)]


@pytest.mark.parametrize("mode,recover,calls", [("shadow", False, 1), ("1", True, 2), ("1", False, 2)])
def test_jacobian(monkeypatch, mode, recover, calls):
    monkeypatch.setenv("WIGGLE_VALIDATE_JACOBIAN", mode)
    prober = ActiveJacobianProber(3)
    trace = ex.new_trace(frame())

    def candidate(env, tracker, prev, delta, returns):
        returns.extend(observations(1. if recover and trace.get("retry_used") else -1.))
        return J.copy(), frame()

    monkeypatch.setattr(prober, "_translation", candidate)
    token = ex.current.set(trace)
    try:
        if mode == "1" and not recover:
            with pytest.raises(ex.UnreliableJacobian):
                prober.probe_translation(None, None, J)
        else:
            out, _ = prober.probe_translation(None, None, J)
            np.testing.assert_array_equal(out, J)
        assert trace["reprobes"] == calls and trace["probes"][0]["reason"] == "no_predictive_gain"
        if recover:
            assert not trace["probes"][-1]["would_reject"]
    finally:
        ex.current.reset(token)


def test_stale_rows_and_unobserved_axes():
    checks = observations()
    checks[1][-1][0:2] = False
    q = ex.check_translation(J, frame(), checks)
    assert q["would_reject"] and q["rank"] == 2 and q["views"] == 1
    assert ex.check_translation(J, frame(), observations())["dual_agreement"]
    assert ex.check_translation(J * np.nan, frame(), observations())["reason"] == "non_finite"


def test_rejected_probe_blocks_next_move(monkeypatch):
    from wiggle2click.agent import WiggleToClickAgent
    from wiggle2click.types import GUICommand
    monkeypatch.setenv("WIGGLE_VALIDATE_JACOBIAN", "1")
    agent = WiggleToClickAgent(None)
    agent.J, agent.state = J.copy(), frame()
    attempted = []

    def reject(*args):
        raise ex.UnreliableJacobian(frame())

    def command(*args):
        attempted.append(1)
        reject()

    monkeypatch.setattr(agent, "_execute_command", command)
    monkeypatch.setattr(agent.prober, "probe_translation", reject)
    for _ in range(2):
        result, *_ = agent.execute_command(None, GUICommand(action="click"), None)
        assert not result.converged and result.exit_reason == "jacobian_unreliable"
        assert ex.current.get() is None
    assert len(attempted) == 1


def test_rigid_and_forced_anchors():
    st = TrackingState(np.arange(12.), np.ones(12), np.array([10.,20.,30.,40.]), np.ones(4))
    assert ex.modes(st, ("W", None)) == ["W", "rigid"]
    assert list(st.tcp_pixels(locked_modes=("W", None))) == [4., 5., 30., 40.]
