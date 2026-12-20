"""Online/offline contract checks that need neither LIBERO nor a live server."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from wiggle2click.agent import WiggleToClickAgent
from wiggle2click.calibrated import CalibratedHand
from wiggle2click.planner_format import PlannerFormatError
from wiggle2click.semantic import (
    SYS,
    grounder_question,
    history_line,
    parse_points,
    planner_text,
)
from wiggle2click.types import CameraBatch, TrackingState
from wiggle2click.vlm import (
    OpenAICompatibleGUIAgent,
    gui_command_from_action,
    render_cursor_overlay,
)

POINTS = '{"v1":{"point_2d":[400,500]},"v2":{"point_2d":[500,500]}}'
J = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]])
STATE = TrackingState(np.full(4, 100.0), np.ones(4))
BATCH = CameraBatch(
    np.zeros((201, 201, 3), np.uint8), np.ones((201, 201, 3), np.uint8), wrist=np.ones((96, 96, 3), np.uint8)
)
COMMAND = dict(action="click", target="the narrow band below the lid", grounder_mode="object")


def backend(monkeypatch, text, reasoning=None, finish="stop"):
    client = Mock()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: client))
    vlm = OpenAICompatibleGUIAgent(
        model="test", base_url="http://localhost", prompt_mode="semantic_click", enable_thinking=True
    )
    msg = SimpleNamespace(content=text, reasoning=reasoning)
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish)]
    )
    return vlm


@pytest.mark.parametrize("mode", ["air", "object"])
def test_two_raw_views_single_call(monkeypatch, mode):
    vlm = backend(monkeypatch, POINTS)
    cmd = gui_command_from_action(dict(COMMAND, grounder_mode=mode))
    g = vlm.ground_target_dual_view(cmd.target, BATCH, STATE, J, grounder_format_override=cmd.grounder_mode)
    req = vlm.client.chat.completions.create
    req.assert_called_once()
    body = req.call_args.kwargs
    parts = body["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url", "text", "image_url", "text"]
    assert [p["text"] for p in parts[::2]] == ["VIEW 1:", "VIEW 2:", grounder_question(mode, cmd.target)]
    assert not body["extra_body"]["chat_template_kwargs"]["enable_thinking"]
    assert g["epipolar_consistent"] and g["point_v1"] == [400, 500]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "[]",
        '{"v1":{"point_2d":[1,2]}}',
        POINTS.replace("400", "1.0"),
        POINTS.replace("400", "-1"),
        POINTS.replace("400", "true"),
        POINTS.replace("400", "1001"),
        POINTS.replace("v2", "v1"),
    ],
)
def test_bad_pairs_rejected(bad):
    with pytest.raises(ValueError):
        parse_points(bad)


def test_inconsistent_pair_stops_motion(monkeypatch):
    vlm = backend(monkeypatch, POINTS.replace("[500,500]", "[500,900]"))
    a = WiggleToClickAgent(vlm)
    a.state, a.J = STATE, J
    a.config.enable_self_discovery = False
    a.servo = Mock()
    env = SimpleNamespace(gripper_opening_m=lambda: 0.08)
    result, *_ = a.execute_command(env, gui_command_from_action(COMMAND), BATCH)
    assert result.epipolar_rejected and result.steps_taken == 0
    assert not a.servo.method_calls


def predict(vlm, history):
    return vlm.predict(
        render_cursor_overlay(BATCH, STATE), "grab", history, batch=BATCH, state=STATE, gripper_status="OPEN"
    )


@pytest.mark.parametrize(
    "text, reasoning",
    [
        ("", json.dumps(COMMAND)),
        ("<think>" + json.dumps(COMMAND) + "</think>", None),
        ('</think>{"action":"click","view1":[1,2],"view2":[1,2]}', None),
        ('</think>{"action":"click","air_target":"top"}', None),
    ],
)
def test_no_action_from_thinking_or_direct_pixel_fallback(monkeypatch, text, reasoning):
    vlm = backend(monkeypatch, text, reasoning)
    with pytest.raises(PlannerFormatError):
        predict(vlm, [])
    vlm.client.chat.completions.create.assert_called_once()


def test_prompt_matches_sft_and_preserves_full_history(monkeypatch):
    vlm = backend(monkeypatch, json.dumps(COMMAND), reasoning="observation")
    lines = [history_line(i, COMMAND, "OK [grounded points omitted]") for i in range(1, 16)]
    assert predict(vlm, lines).grounder_mode == "object"
    assert vlm.last_semantic_action == COMMAND
    assert vlm.system_prompt == SYS
    assert lines[0] in vlm.last_prompt_text and lines[-1] in vlm.last_prompt_text
    assert "grounded points" not in vlm.last_prompt_text
    assert planner_text("grab", "state", lines).endswith(lines[-1] + "\nReturn exactly one next action.")


def test_calibrated_tracker_never_moves_to_probe():
    adapter = SimpleNamespace(
        gripper_opening_m=lambda: 0.08, _ee_pos=lambda: np.zeros(3), _ee_rotmat=lambda: np.eye(3)
    )
    tracker = CalibratedHand(adapter)
    tracker.cameras = {
        "agentview": (np.array([0, 0, 1]), np.eye(3), 200.0),
        "sideview": (np.array([1, 0, 0]), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), 200.0),
    }
    a = WiggleToClickAgent(None, tracker)
    assert not a.config.enable_self_discovery
    J1, _ = a.prober.probe(adapter, tracker)
    J2, _ = a.prober.probe_translation(adapter, tracker, J1)
    np.testing.assert_array_equal(J1, J2)
    assert J1.shape == (12, 4)
