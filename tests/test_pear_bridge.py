"""Automated unit & integration tests for the Wiggle-to-Click (v9.8.5b) x PEAR RL Bridge."""

from __future__ import annotations

import importlib.util
import json
from multiprocessing import Pipe
from pathlib import Path
import subprocess
import sys
import threading
import types
from typing import Any
import numpy as np
import pytest

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.envs.synthetic import SyntheticTabletopEnv, TabletopConfig
from wiggle2click.geometry import ProbeConfig
from wiggle2click.servo import BroydenServoConfig
import wiggle2click.tracker as tracker_mod
from wiggle2click.tracker import GroundTruthNoisyTracker
from wiggle2click.types import CameraBatch, GUICommand
from wiggle2click.vlm import (
    BaseGUIAgent,
    PURE_RL_DIRECT_COORDS_SYSTEM_PROMPT,
    PURE_SYSTEM_PROMPT,
    render_cursor_overlay_views,
)


def _install_pear_shim(monkeypatch: pytest.MonkeyPatch) -> tuple[type, type, type]:
    """Install minimal in-memory PEAR protocol/sim base classes matching patched upstream pear."""
    pear_pkg = types.ModuleType("pear")
    pear_agent_loop = types.ModuleType("pear.agent_loop")
    pear_protocol = types.ModuleType("pear.agent_loop.protocol")
    pear_sim = types.ModuleType("pear.sim")
    pear_sim_env = types.ModuleType("pear.sim.env")
    pear_sim_process = types.ModuleType("pear.sim.process")
    pear_sim_schemas = types.ModuleType("pear.sim.schemas")

    class InvalidAction(ValueError):
        pass

    class EpisodeLost(RuntimeError):
        pass

    class JsonBlockProtocol:
        @staticmethod
        def system_prompt(template: str, environment: str, instruction: str) -> str:
            section = f"## ENVIRONMENT\n\n{environment}\n\n" if environment else ""
            return template.replace("{environment}", section).replace("{instruction}", instruction)

        @staticmethod
        def check_action(action: Any, schema: dict) -> None:
            if not isinstance(action, dict):
                raise InvalidAction("not a dict")

        @staticmethod
        def turn_text(state: Any, reminder: str) -> str:
            return json.dumps(state) + "\n\n" + reminder

    class BaseEnv:
        SYSTEM_PROMPT_TEMPLATE = None
        ENVIRONMENT_PROMPT = ""
        SCHEMA: dict = {}
        CAMERAS: tuple = ()
        LOG_KEYS: tuple = ()

        @classmethod
        def environment_prompt(cls, result: dict) -> str:
            return cls.ENVIRONMENT_PROMPT

        @classmethod
        def validate_action(cls, action: Any) -> None:
            JsonBlockProtocol.check_action(action, cls.SCHEMA)

        @classmethod
        def format_turn_text(cls, result: dict, reminder: str) -> str:
            return JsonBlockProtocol.turn_text(result["state"], reminder)

    class StatefulEnv(BaseEnv):
        OPEN_OP = "open"
        STEP_OP = "step"
        CLOSE_OP = "close"
        WARM_UP_OP = "warm"
        REUSE_PROCESS = False
        CLOSE_TIMEOUT_S = 30.0

        @classmethod
        def run(cls, conn) -> None:
            env = None
            conn.send("ready")
            try:
                while True:
                    try:
                        request = conn.recv()
                    except EOFError:
                        break
                    try:
                        if request["op"] == cls.STEP_OP:
                            reply = env.step(request["action"])
                        elif request["op"] == cls.CLOSE_OP:
                            if env is not None:
                                env.close()
                                env = None
                            reply = {}
                        else:
                            if env is not None:
                                env.close()
                                env = None
                            env = cls(**request["env_args"])
                            res = env.open()
                            reply = res if request["op"] == cls.OPEN_OP else {}
                    except EpisodeLost:
                        break
                    except Exception as exc:
                        reply = {"error": str(exc)}
                    conn.send(reply)
            finally:
                if env is not None:
                    env.close()

    class SimulatorProcess:
        PEAR_ROOT = Path(__file__).resolve().parents[1]

        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class ServerContext:
        def __init__(self, config, log_dir, gpu_ids, log):
            self.config = config
            self.log_dir = log_dir
            self.gpu_ids = gpu_ids
            self.log = log

    pear_protocol.InvalidAction = InvalidAction
    pear_protocol.JsonBlockProtocol = JsonBlockProtocol
    pear_sim_env.BaseEnv = BaseEnv
    pear_sim_env.StatefulEnv = StatefulEnv
    pear_sim_env.EpisodeLost = EpisodeLost
    pear_sim_process.SimulatorProcess = SimulatorProcess
    pear_sim_schemas.EnvResult = dict
    pear_sim_schemas.ServerContext = ServerContext

    for name, mod in (
        ("pear", pear_pkg),
        ("pear.agent_loop", pear_agent_loop),
        ("pear.agent_loop.protocol", pear_protocol),
        ("pear.sim", pear_sim),
        ("pear.sim.env", pear_sim_env),
        ("pear.sim.process", pear_sim_process),
        ("pear.sim.schemas", pear_sim_schemas),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return InvalidAction, EpisodeLost, StatefulEnv


def _load_wiggle_libero_module():
    mod_path = Path(__file__).resolve().parents[1] / "pear_bridge/wiggle_libero/env.py"
    spec = importlib.util.spec_from_file_location("pear_wiggle_libero_env_under_test", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wiggle_libero_env_sam2_gpu_colocation_and_zero_privileged_tracker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """WiggleLiberoEnv enforces zero-calibration real SAM 2.1 + GPU 3 EGL colocation and rejects privileged trackers."""
    _install_pear_shim(monkeypatch)
    mod = _load_wiggle_libero_module()
    WiggleLiberoEnv = mod.WiggleLiberoEnv
    ServerContext = sys.modules["pear.sim.schemas"].ServerContext

    # Zero privileged simulator tracker exists in wiggle2click.tracker
    assert not hasattr(tracker_mod, "MuJoCoNoisyKeypointTracker")

    # Defaults align 100% with zander + real SAM 2.1
    monkeypatch.delenv("WIGGLE_TRACKER_TYPE", raising=False)
    env = WiggleLiberoEnv(suite="libero_goal", task_id=0, trial_id=0)
    assert env.tracker_type == "sam2"
    assert env.render_size == 512
    assert env.wrist_render_size == 256
    assert env.max_turns == 16

    # Reject any attempt to select a privileged simulator tracker
    monkeypatch.setenv("WIGGLE_TRACKER_TYPE", "mujoco_noisy")
    env_bad = WiggleLiberoEnv(suite="libero_goal", task_id=0, trial_id=0)
    with pytest.raises(ValueError, match="zero-calibration pure-RGB trackers"):
        env_bad._build_tracker()

    # Single-GPU (4xH100 GPU 3) colocation: both CUDA_VISIBLE_DEVICES and MUJOCO_EGL_DEVICE_ID bind to GPU 3
    monkeypatch.delenv("WIGGLE_TRACKER_TYPE", raising=False)
    monkeypatch.delenv("WIGGLE_EGL_DEVICE_ID", raising=False)
    ctx_single = ServerContext(
        config={
            "tracker_type": "sam2",
            "sam2_gpus": "3",
            "sam2_ckpt": "/weights/sam2.1_hiera_large.pt",
            "grounder_url": "http://127.0.0.1:18100/v1",
        },
        log_dir=tmp_path / "server_00",
        gpu_ids=[],
        log=None,
    )
    procs, cap = WiggleLiberoEnv.setup_env(ctx_single)
    assert cap == 1 and len(procs) == 1
    env_vars = procs[0].args[4]
    assert env_vars["WIGGLE_TRACKER_TYPE"] == "sam2"
    assert env_vars["CUDA_VISIBLE_DEVICES"] == "3"
    assert env_vars["MUJOCO_GL"] == "egl"
    assert env_vars["PYOPENGL_PLATFORM"] == "egl"
    assert env_vars["MUJOCO_EGL_DEVICE_ID"] == "3"
    assert env_vars["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert env_vars["SAM2_CHECKPOINT"] == "/weights/sam2.1_hiera_large.pt"

    # Multi-GPU scale-up (e.g. 8xB300 / 32xH200) deterministically spreads workers across WIGGLE_SAM2_GPUS
    picked = {
        WiggleLiberoEnv._pick_sam2_gpu(
            "0,1,2,3",
            ServerContext(config={}, log_dir=tmp_path / f"worker_{i:02d}", gpu_ids=[], log=None),
        )
        for i in range(24)
    }
    assert picked == {"0", "1", "2", "3"}

    # Explicit WIGGLE_EGL_DEVICE_ID container override is honored
    monkeypatch.setenv("WIGGLE_EGL_DEVICE_ID", "0")
    procs_ov, _ = WiggleLiberoEnv.setup_env(ctx_single)
    assert procs_ov[0].args[4]["CUDA_VISIBLE_DEVICES"] == "3"
    assert procs_ov[0].args[4]["MUJOCO_EGL_DEVICE_ID"] == "0"


def test_agent_step_turn_done_guard_and_connection_error_propagation():
    """WiggleToClickAgent.step_turn() shares exact done-holding guard and propagates Grounder ConnectionError."""

    class _MockGrounderVLM(BaseGUIAgent):
        def __init__(self, fail_mode: str = "none"):
            self.fail_mode = fail_mode

        def predict(self, *args, **kwargs):
            raise RuntimeError("unused")

        def ground_target_dual_view(self, query, batch, state, J, tau_epi=0.22):
            if self.fail_mode == "transport":
                raise ConnectionError("Frozen Grounder HTTP 503")
            if self.fail_mode == "parse":
                raise ValueError("No valid bbox_2d returned")
            p1, p2 = env.project_point_both_views(env.obj_pos)
            return {
                "query": query,
                "bbox_v1": [400.0, 400.0, 600.0, 600.0],
                "bbox_v2": [400.0, 400.0, 600.0, 600.0],
                "center_v1_px": p1,
                "center_v2_px": p2,
                "center_v1_norm1000": [500.0, 500.0],
                "center_v2_norm1000": [500.0, 500.0],
                "epipolar_residual": 0.02,
                "epipolar_consistent": True,
                "epipolar_disambiguated": False,
                "epipolar_line_v2": None,
                "ground_time_s": 0.12,
                "v1_reasoning": "",
                "v2_reasoning": "",
            }

    env = SyntheticTabletopEnv(TabletopConfig(seed=11))
    env.reset(ee_pos=np.array([0.0, 0.0, 0.22]), obj_pos=np.array([0.05, -0.03, 0.04]))
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0)
    vlm = _MockGrounderVLM(fail_mode="none")
    agent = WiggleToClickAgent(
        vlm=vlm,
        tracker=tracker,
        config=WiggleToClickConfig(
            dof=4,
            mode="fingertips",
            max_vlm_turns=16,
            enable_self_discovery=False,
            early_stop_on_success=False,
            probe=ProbeConfig(delta_trans=0.015, delta_rot=np.deg2rad(10.0)),
            servo=BroydenServoConfig(pixel_tol=2.0, max_servo_steps=35),
        ),
    )
    agent.initialize(env)

    # 1. Semantic click resolves & populates cmd.view1 / cmd.view2 (needed for Phase B2 logging!)
    batch = env.read_cameras()
    cmd_click = GUICommand(action="click", target="red block", approach="top", z_offset_cm=0.0)
    out, _, _, done, _ = agent.step_turn(env, cmd_click, batch, turn_idx=0, max_turns=16)
    assert not done
    assert cmd_click.view1 is not None and cmd_click.view2 is not None
    assert "Current gripper TCP cursor:" in agent.format_cursor_and_gripper_text(env, batch)

    # 2. Render split cursor overlay views cleanly
    im1, im2 = render_cursor_overlay_views(batch, agent.state)
    assert im1.shape == batch.view1.shape and im2.shape == batch.view2.shape

    # 3. Non-fatal grounding parse error returns feedback instead of crashing
    vlm.fail_mode = "parse"
    out_parse, _, _, done_parse, _ = agent.step_turn(
        env, GUICommand(action="click", target="ambiguous"), env.read_cameras(), turn_idx=1, max_turns=16
    )
    assert not done_parse
    assert "Execution/grounding error" in out_parse.message

    # 4. Dead Grounder transport ConnectionError propagates so PEAR can cleanly restart episode
    vlm.fail_mode = "transport"
    with pytest.raises(ConnectionError, match="503"):
        agent.step_turn(env, GUICommand(action="click", target="red block"), env.read_cameras(), turn_idx=2, max_turns=16)

    # 5. Done holding guard bounces back once when holding, then terminates on 2nd done
    vlm.fail_mode = "none"
    agent.step_turn(env, GUICommand(action="gripper", gripper_state="close"), env.read_cameras(), turn_idx=3, max_turns=16)
    out_d1, _, _, done_d1, _ = agent.step_turn(env, GUICommand(action="done"), env.read_cameras(), turn_idx=4, max_turns=16)
    assert not done_d1 and "DONE rejected" in out_d1.message
    out_d2, _, _, done_d2, _ = agent.step_turn(env, GUICommand(action="done"), env.read_cameras(), turn_idx=5, max_turns=16)
    assert done_d2 and "DONE" in out_d2.message


def test_wiggle_libero_env_protocol_validation_and_warm_reuse(monkeypatch: pytest.MonkeyPatch):
    """Test exact v9.8.5b prompt/observation alignment, validation, zero duplicate SAM2 updates, and REUSE_PROCESS."""
    InvalidAction, _, StatefulEnv = _install_pear_shim(monkeypatch)
    JsonBlockProtocol = sys.modules["pear.agent_loop.protocol"].JsonBlockProtocol
    mod = _load_wiggle_libero_module()
    WiggleLiberoEnv = mod.WiggleLiberoEnv
    WiggleLiberoDirectEnv = mod.WiggleLiberoDirectEnv

    # Alignment checks with v9.8.5b exact inference specs
    assert WiggleLiberoEnv.RENDER_SIZE == 512
    assert WiggleLiberoEnv.WRIST_RENDER_SIZE == 256
    assert WiggleLiberoEnv.DEFAULT_MAX_TURNS == 16
    assert WiggleLiberoEnv.REUSE_PROCESS is True
    assert WiggleLiberoEnv.SYSTEM_PROMPT_TEMPLATE == PURE_SYSTEM_PROMPT
    assert WiggleLiberoEnv.ENVIRONMENT_PROMPT == ""
    assert JsonBlockProtocol.system_prompt(
        WiggleLiberoEnv.SYSTEM_PROMPT_TEMPLATE, WiggleLiberoEnv.ENVIRONMENT_PROMPT, "pick up the bowl"
    ) == PURE_SYSTEM_PROMPT
    assert WiggleLiberoEnv.CAMERAS == (
        "Image 1 — VIEW 1:",
        "Image 2 — VIEW 2:",
        "Image 3 — WRIST VIEW (close-up eye-in-hand camera looking directly between the fingers):",
    )
    assert "{instruction}" in PURE_RL_DIRECT_COORDS_SYSTEM_PROMPT

    # Validation: frozen_grounder accepts all 5 orthogonal actions and rejects legacy 'pinch'
    for valid_act in (
        {"action": "click", "target": "black bowl", "approach": "top", "z_offset_cm": 5},
        {"action": "click", "view1": [400, 500], "view2": [520, 480], "approach": "direct"},
        {"action": "rotate", "angle_deg": 45},
        {"action": "rotate", "finger_direction_v1": [0, 1]},
        {"action": "rotate", "wrist_direction_v1": [1, 0]},
        {"action": "rotate", "wrist_direction_v2": [-1, 0]},
        {"action": "drag", "start_target": "current", "direction_v1": [1, 0], "distance_cm": 18},
        {"action": "gripper", "state": "close"},
        {"action": "done"},
    ):
        WiggleLiberoEnv.validate_action(valid_act)

    # Invalid action (or legacy pinch) raises PEAR InvalidAction
    for invalid_rotation in (
        {"action": "rotate", "wrist_direction_v1": [1, 0], "wrist_direction_v2": [0, -1]},
        {"action": "rotate", "wrist_direction_v2": [1, 0], "angle_deg": 30},
        {"action": "rotate", "end_view1": [100, 400], "end_view2": [200, 400]},
    ):
        with pytest.raises(InvalidAction):
            WiggleLiberoEnv.validate_action(invalid_rotation)
    with pytest.raises(InvalidAction):
        WiggleLiberoEnv.validate_action({"action": "teleport", "x": 1})
    with pytest.raises(InvalidAction):
        WiggleLiberoEnv.validate_action({"action": "click"})
    with pytest.raises(InvalidAction, match="pinch"):
        WiggleLiberoEnv.validate_action({"action": "pinch", "target": "black bowl"})

    # Direct-coords mode forbids semantic target (other than 'current')
    WiggleLiberoDirectEnv.validate_action({"action": "click", "target": "current", "z_offset_cm": -6})
    WiggleLiberoDirectEnv.validate_action({"action": "click", "view1": [400, 500], "view2": [520, 480]})
    with pytest.raises(InvalidAction, match="direct_coords"):
        WiggleLiberoDirectEnv.validate_action({"action": "click", "target": "black bowl"})

    # format_observation matches v9.8.5b OpenAICompatibleGUIAgent.predict(): 3 labelled images FIRST, then user_text
    dummy_imgs = ["im1", "im2", "im3"]
    obs = WiggleLiberoEnv.format_observation(
        {
            "instruction": "put the black bowl on the plate",
            "images": dummy_imgs,
            "state": {
                "turn": 2,
                "max_turns": 16,
                "cursor_and_gripper": (
                    "Current gripper TCP cursor: VIEW 1 = [500, 500], VIEW 2 = [510, 490] (in [0..1000]).\n"
                    "Current gripper state: OPEN (finger gap 8.0 cm)"
                ),
                "history": [
                    "Turn 1 [click(target='black bowl', z=+5cm)]: Converged in 5 steps.",
                    "PROPRIOCEPTIVE ALERT: SLIPPED OUT",
                ],
                "slip_alert": "PROPRIOCEPTIVE ALERT: SLIPPED OUT",
            },
        },
        "ignored reminder",
    )
    assert obs is not None and len(obs) == 7
    assert [b["type"] for b in obs] == ["text", "image", "text", "image", "text", "image", "text"]
    assert obs[0]["text"] == "Image 1 — VIEW 1:" and obs[1]["image"] == "im1"
    assert obs[2]["text"] == "Image 2 — VIEW 2:" and obs[3]["image"] == "im2"
    assert obs[4]["text"].startswith("Image 3 — WRIST VIEW") and obs[5]["image"] == "im3"
    txt = obs[6]["text"]
    assert txt.startswith("Task instruction: put the black bowl on the plate\n")
    assert "Current gripper TCP cursor: VIEW 1 = [500, 500]" in txt
    assert "Execution history:\n- Turn 1 [click(target='black bowl', z=+5cm)]: Converged in 5 steps." in txt
    assert "- PROPRIOCEPTIVE ALERT: SLIPPED OUT" in txt
    assert txt.endswith("Look carefully at the latest dual-view images and gripper state, then emit the single next 2D GUI JSON action.")
    assert WiggleLiberoEnv.format_observation({"images": None}, "") is None

    # Verify cached _last_batch prevents redundant stationary-frame tracker.update() calls in step()
    update_calls = []

    class _CountingTracker:
        def update(self, batch):
            update_calls.append(batch)
            return "state_ok"

    class _FakeEnv:
        def read_cameras(self):
            return CameraBatch(
                view1=np.zeros((16, 16, 3), dtype=np.uint8),
                view2=np.zeros((16, 16, 3), dtype=np.uint8),
                wrist=np.zeros((8, 8, 3), dtype=np.uint8),
            )

        def is_success(self):
            return False

    class _FakeAgent:
        def __init__(self):
            self.tracker = _CountingTracker()
            self.state = "state_init"

        def step_turn(self, env, cmd, batch_before, turn_idx, max_turns):
            from wiggle2click.types import ServoOutcome

            return (
                ServoOutcome(converged=True, contact_triggered=False, steps_taken=3, final_pixel_error=1.0, reprobe_count=0, message="OK"),
                None,
                None,
                False,
                None,
            )

        def format_cursor_and_gripper_text(self, env, batch, state, prompt_mode="pure"):
            return "Current gripper state: OPEN"

    w_env = WiggleLiberoEnv(suite="libero_goal", task_id=0, trial_id=0)
    w_env.env = _FakeEnv()
    w_env.agent = _FakeAgent()
    w_env.instruction = "test task"
    w_env._last_batch = w_env.env.read_cameras()
    monkeypatch.setattr(w_env, "_render_result_images", lambda b: ["i1", "i2", "i3"])
    res_step = w_env.step({"action": "rotate", "angle_deg": 20})
    assert len(update_calls) == 1, "step() must NOT re-feed stationary batch_before into SAM 2.1!"
    assert res_step["state"]["history"] == ["Turn 1 [rotate(angle=+20deg)]: OK"]

    # The turn-24 observation must retain even early feedback and separate slip alerts.
    w_env.max_turns = 24
    alert = "PROPRIOCEPTIVE ALERT: SLIPPED OUT"
    w_env.history.append(alert)
    for _ in range(2, 24):
        latest = w_env.step({"action": "rotate", "angle_deg": 20})
    expected = [f"Turn {i} [rotate(angle=+20deg)]: OK" for i in range(1, 24)]
    expected.insert(1, alert)
    assert latest["state"]["history"] == expected
    assert res_step["state"]["history"] == expected[:1]  # earlier snapshots are independent
    blocks = WiggleLiberoEnv.format_observation(latest, "")
    assert [b["image"] for b in blocks if b["type"] == "image"] == ["i1", "i2", "i3"]
    assert [s[2:] for s in blocks[-1]["text"].splitlines() if s.startswith("- ")] == expected

    # Verify StatefulEnv.run() warm reuse over real multiprocessing Pipe (OPEN -> STEP -> CLOSE -> OPEN -> EOF)
    opened_count = []
    closed_count = []

    class _DummyReusableEnv(StatefulEnv):
        REUSE_PROCESS = True

        def __init__(self, ep_id: int):
            self.ep_id = ep_id

        def open(self):
            opened_count.append(self.ep_id)
            return {"done": False, "ep_id": self.ep_id}

        def step(self, action):
            return {"done": False, "echo": action, "ep_id": self.ep_id}

        def close(self):
            closed_count.append(self.ep_id)

    parent_conn, child_conn = Pipe()
    t = threading.Thread(target=_DummyReusableEnv.run, args=(child_conn,), daemon=True)
    t.start()
    assert parent_conn.recv() == "ready"

    parent_conn.send({"op": StatefulEnv.OPEN_OP, "env_args": {"ep_id": 1}})
    assert parent_conn.recv()["ep_id"] == 1
    parent_conn.send({"op": StatefulEnv.STEP_OP, "action": {"action": "rotate", "angle_deg": 15}})
    assert parent_conn.recv()["echo"]["angle_deg"] == 15
    parent_conn.send({"op": StatefulEnv.CLOSE_OP})
    assert parent_conn.recv() == {}
    # Reuse the SAME worker loop for episode 2 without exiting!
    parent_conn.send({"op": StatefulEnv.OPEN_OP, "env_args": {"ep_id": 2}})
    assert parent_conn.recv()["ep_id"] == 2
    parent_conn.close()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert opened_count == [1, 2]
    assert closed_count == [1, 2]


def test_pear_bridge_shell_scripts_syntax_and_patch_format():
    """All shell scripts pass `bash -n`, patch covers all 5 PEAR hooks, and configs align with v9.8.5b + SAM 2.1."""
    root = Path(__file__).resolve().parents[1]
    scripts = [
        root / "scripts/install_pear_bridge.sh",
        root / "pear_bridge/recipes/qwen3_5_9b.sh",
        root / "pear_bridge/recipes/start_ray_4xh100.sh",
        root / "pear_bridge/recipes/run_phase_a_4xh100.sh",
        root / "pear_bridge/recipes/run_pear_3d_baseline_4xh100.sh",
        root / "pear_bridge/recipes/start_ray_8xb300.sh",
        root / "pear_bridge/recipes/run_8xb300.sh",
    ]
    for sh in scripts:
        assert sh.exists(), f"Missing script {sh}"
        p = subprocess.run(["bash", "-n", str(sh)], text=True, capture_output=True)
        assert p.returncode == 0, f"bash -n failed on {sh}: {p.stderr}"

    patch_p = root / "pear_bridge/patches/pear_stateful_hooks.patch"
    txt = patch_p.read_text()
    for target in (
        "a/pear/agent_loop/agent_loop.py",
        "a/pear/agent_loop/grounder_proxy.py",
        "a/pear/agent_loop/tool_parser.py",
        "a/pear/envs/tool.py",
        "a/pear/sim/env.py",
        "a/pear/sim/server.py",
        "a/pear/trainer/replay_buffer.py",
        "a/pear/trainer/trainer.py",
    ):
        assert target in txt
    for json_p in (root / "pear_bridge/wiggle_libero/configs").glob("*.json"):
        data = json.loads(json_p.read_text())
        assert data["env_class"] == "pear.envs.wiggle_libero.env.WiggleLiberoEnv"

    # Verify YAML configs & recipes default to 100% real SAM 2.1 + GPU 3 colocation (12 workers, empirically verified 3.66 GiB/worker) + 8192 cap + 40960 budget
    for yaml_p in (root / "pear_bridge/wiggle_libero/configs").glob("*.yaml"):
        ytxt = yaml_p.read_text()
        assert "mujoco_noisy" not in ytxt
        assert "sam2" in ytxt and "12" in ytxt
        assert "max_turn_tokens" in ytxt and "8192" in ytxt
        assert "40960" in ytxt
    ray_txt = (root / "pear_bridge/recipes/start_ray_4xh100.sh").read_text()
    assert "GROUNDER_GPU_MEM_UTIL:-0.40" in ray_txt
    assert "WIGGLE_SERVERS:-12" in ray_txt
    phase_a_txt = (root / "pear_bridge/recipes/run_phase_a_4xh100.sh").read_text()
    assert "WIGGLE_TRACKER_TYPE:-sam2" in phase_a_txt
    assert "WIGGLE_SAM2_GPUS:-3" in phase_a_txt
    assert "WIGGLE_MAX_TURN_TOKENS:-8192" in phase_a_txt
    assert "MAX_RESPONSE:-40960" in phase_a_txt
    assert "mujoco_noisy" not in phase_a_txt

    # Verify 8xB300 high-speed scripts: no GPU model assertion, Option 1 defaults, 8192 cap, 96 SAM2/EGL on GPUs 4-7
    b300_run_txt = (root / "pear_bridge/recipes/run_8xb300.sh").read_text()
    b300_ray_txt = (root / "pear_bridge/recipes/start_ray_8xb300.sh").read_text()
    assert "nvidia-smi" not in b300_run_txt and "nvidia-smi" not in b300_ray_txt
    assert "GPU:-b300_8gpu" in b300_run_txt
    assert "WIGGLE_SAM2_GPUS:-4,5,6,7" in b300_run_txt
    assert "WIGGLE_SESSION_CAP:-96" in b300_run_txt
    assert "ROLLOUT_GPU_MEM_UTIL:-0.50" in b300_run_txt
    assert "WIGGLE_MAX_TURN_TOKENS:-8192" in b300_run_txt
    assert "WIGGLE_JOINT_GROUNDER:-1" in b300_run_txt
    assert "WIGGLE_STATELESS_PLANNER:-1" in b300_run_txt
    assert "WIGGLE_MAX_TURNS:-24" in b300_run_txt
    assert "WIGGLE_PURE_AIR_AVOIDANCE:-0" in b300_run_txt
    assert "WIGGLE_GROUNDER_EPI_GATING:-1" in b300_run_txt
    assert "WIGGLE_GROUNDER_FORMAT:-hybrid" in b300_run_txt
    assert "ROLLOUT_TEMP:-1.0" in b300_run_txt
    assert "WIGGLE_GROUNDER_TEMPERATURE:-$ROLLOUT_TEMP" in b300_run_txt
    assert 'actor_rollout_ref.rollout.temperature="$ROLLOUT_TEMP"' in b300_run_txt
    assert "WIGGLE_GROUNDER_EPI_PENALTY:-0.65" in b300_run_txt
    assert "WIGGLE_GROUNDER_PARSE_PENALTY:-1.0" in b300_run_txt
    assert "WIGGLE_GROUNDER_ADV_SCALE:-2.5" in b300_run_txt
    assert "WIGGLE_GROUNDER_ADV_MEAN_CAP:-0.0" in b300_run_txt
    assert "BATCH:-32" in b300_run_txt
    assert "WIGGLE_ADAPTIVE_SAMPLING:-0" in b300_run_txt
    assert "ACTOR_LR:-2e-6" in b300_run_txt
    assert "ACTOR_ENTROPY_COEFF:-0.0" in b300_run_txt
    assert "ACTOR_USE_KL_LOSS:-True" in b300_run_txt
    assert "ACTOR_KL_LOSS_COEFF:-0.002" in b300_run_txt
    assert "ACTOR_KL_LOSS_TYPE:-low_var_kl" in b300_run_txt
    assert "WIGGLE_GROUNDER_EPI_GATING:-1" in phase_a_txt
    assert "WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE:-0.05" in phase_a_txt
    assert "WIGGLE_GROUNDER_EPI_PENALTY:-0.65" in phase_a_txt
    assert "WIGGLE_GROUNDER_PARSE_PENALTY:-1.0" in phase_a_txt
    assert "WIGGLE_GROUNDER_ADV_MEAN_CAP:-0.0" in phase_a_txt
    assert "WIGGLE_GROUNDER_FORMAT:-hybrid" in phase_a_txt
    assert "WIGGLE_PURE_AIR_AVOIDANCE:-0" in phase_a_txt
    assert "ACTOR_ENTROPY_COEFF:-0.0" in phase_a_txt
    assert "ACTOR_USE_KL_LOSS:-True" in phase_a_txt
    assert "ACTOR_KL_LOSS_COEFF:-0.002" in phase_a_txt
    assert "WIGGLE_ADAPTIVE_SAMPLING:-0" in phase_a_txt
    assert (root / "docs/RL_SETUP_DEBUG_AND_8xB300.md").exists()


def test_patched_tool_parser_extract_last_json_object():
    """Verify patched PEAR JsonBlockToolParser handles braces-in-thought, untagged fences, bare JSON & trailing commas."""
    import re as _re

    root = Path(__file__).resolve().parents[1]
    patch_txt = (root / "pear_bridge/patches/pear_stateful_hooks.patch").read_text()
    # Extract the added _extract_last_json_object staticmethod directly from the patch and exec it
    m = _re.search(
        r"(\+\s+@staticmethod\n\+\s+def _extract_last_json_object.*?)\n \n",
        patch_txt,
        flags=_re.DOTALL,
    )
    assert m is not None
    src_lines = [ln[1:] for ln in m.group(1).splitlines() if ln.startswith("+")]
    # Dedent 4 spaces so it becomes a top-level function
    fn_src = "import json, re\n" + "\n".join(
        ln[4:] if ln.startswith("    ") else ln for ln in src_lines if "@staticmethod" not in ln
    )
    ns: dict[str, Any] = {}
    exec(fn_src, ns)
    extract = ns["_extract_last_json_object"]

    # 1. Braces inside thought string (would break PEAR's stock non-greedy \{.*?\})
    s1 = '```json\n{"thought": "align {bowl} -> {plate}", "action": "click", "target": "black bowl"}\n```'
    assert json.loads(extract(s1))["action"] == "click"

    # 2. Untagged ``` fence
    s2 = '```\n{"thought": "close now", "action": "gripper", "state": "close"}\n```'
    assert json.loads(extract(s2)) == {"thought": "close now", "action": "gripper", "state": "close"}

    # 3. Bare JSON with trailing comma
    s3 = 'Moving arm now.\n{"thought": "finished", "action": "done",}'
    assert json.loads(extract(s3))["action"] == "done"

    # 4. Multiple fenced blocks -> picks LAST valid block
    s4 = '```json\n{"action": "click", "target": "old"}\n```\nActually:\n```json\n{"action": "done"}\n```'
    assert json.loads(extract(s4))["action"] == "done"

    # 5. No JSON -> None
    assert extract("Still thinking without any json block") is None


def test_grounder_temperature_wiring(monkeypatch: pytest.MonkeyPatch):
    """Verify GrounderOnlyBackend respects temperature > 0 even with enable_thinking=False, and defaults to 0.0."""
    import types as _types
    from wiggle2click.vlm import GrounderOnlyBackend

    fake_openai = _types.ModuleType("openai")
    fake_openai.OpenAI = lambda **kw: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    g_zero = GrounderOnlyBackend(model="qwen35-9b", base_url="http://127.0.0.1:18022/v1")
    kw0 = g_zero._build_completion_kwargs([{"role": "user", "content": "hi"}], think_flag=False, max_tokens=128)
    assert kw0["temperature"] == 0.0
    assert kw0["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False

    g_one = GrounderOnlyBackend(model="qwen35-9b", base_url="http://127.0.0.1:18022/v1", temperature=1.0)
    kw1 = g_one._build_completion_kwargs([{"role": "user", "content": "hi"}], think_flag=False, max_tokens=128)
    assert kw1["temperature"] == 1.0
    assert kw1["top_p"] == 1.0
    assert kw1["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert "presence_penalty" not in kw1


def test_phase_b1_joint_grounder_plumbing(monkeypatch: pytest.MonkeyPatch):
    """Verify Phase B.1 joint-grounder header forwarding and internal key stripping in WiggleLiberoEnv."""
    import types as _types
    from wiggle2click.vlm import GrounderOnlyBackend

    created_clients = []

    class _DummyOpenAI:
        def __init__(self, **kw):
            self.kw = kw
            created_clients.append(kw)

    fake_openai = _types.ModuleType("openai")
    fake_openai.OpenAI = _DummyOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    g = GrounderOnlyBackend(model="qwen35-9b", base_url="http://127.0.0.1:18022/v1", temperature=1.0)
    g.set_joint_grounder("http://127.0.0.1:54321/v1", "ep-uid-123")
    assert g._joint_base_url == "http://127.0.0.1:54321/v1"
    assert created_clients[-1]["base_url"] == "http://127.0.0.1:54321/v1"
    kw = g._build_completion_kwargs([{"role": "user", "content": "hi"}], think_flag=False, max_tokens=128)
    assert kw["extra_headers"] == {"X-Wiggle-Episode-Uid": "ep-uid-123"}

    # Changing only episode_uid reuses the existing client without rebuilding it
    n_clients = len(created_clients)
    g.set_joint_grounder("http://127.0.0.1:54321/v1", "ep-uid-456")
    assert len(created_clients) == n_clients
    kw2 = g._build_completion_kwargs([{"role": "user", "content": "hi"}], think_flag=False, max_tokens=128)
    assert kw2["extra_headers"] == {"X-Wiggle-Episode-Uid": "ep-uid-456"}

    # WiggleLiberoEnv.validate_action strips internal _grounder_* routing keys
    _install_pear_shim(monkeypatch)
    mod = _load_wiggle_libero_module()
    WiggleLiberoEnv = mod.WiggleLiberoEnv
    WiggleLiberoEnv.validate_action(
        {
            "action": "click",
            "target": "black bowl",
            "_grounder_proxy_url": "http://127.0.0.1:54321/v1",
            "_grounder_episode_uid": "ep-uid-456",
        }
    )


def test_p1_epipolar_overlay_disable_and_feedback(monkeypatch: pytest.MonkeyPatch):
    """Verify P1 disable_epipolar_overlay skips green-line re-query, tags clean pairs, and guards overlay with X-Wiggle-Record=0."""
    import types as _types
    from wiggle2click.types import TrackingState
    from wiggle2click.vlm import GrounderOnlyBackend

    fake_openai = _types.ModuleType("openai")
    fake_openai.OpenAI = lambda **kw: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    env = SyntheticTabletopEnv(TabletopConfig(seed=7))
    env.reset(ee_pos=np.array([0.0, 0.0, 0.22]), obj_pos=np.array([0.05, -0.03, 0.04]))
    batch = env.read_cameras()
    tcp1, tcp2 = env.project_point_both_views(env.ee_pos)
    state = TrackingState(pixels=np.concatenate([tcp1, tcp2]), visibility=np.ones(4, dtype=np.float64))
    # Finite-difference 4x3 Jacobian at current TCP
    eps = 1e-3
    J = np.zeros((4, 3), dtype=np.float64)
    for k in range(3):
        dp = np.zeros(3)
        dp[k] = eps
        p1p, p2p = env.project_point_both_views(env.ee_pos + dp)
        p1m, p2m = env.project_point_both_views(env.ee_pos - dp)
        J[0:2, k] = (p1p - p1m) / (2 * eps)
        J[2:4, k] = (p2p - p2m) / (2 * eps)

    # Deliberately inconsistent boxes across V1 & V2 (guaranteed epi > 0.22)
    def _run_case(disable_overlay: bool):
        g = GrounderOnlyBackend(
            model="qwen35-9b",
            base_url="http://127.0.0.1:18022/v1",
            temperature=1.0,
            disable_epipolar_overlay=disable_overlay,
        )
        calls: list[dict[str, Any]] = []
        feedbacks: list[tuple[str, float, bool, float]] = []

        def _fake_call(img_rgb, prompt, max_tokens=None, extra_headers=None):
            calls.append({"headers": dict(extra_headers or {}), "prompt": prompt})
            hdr = extra_headers or {}
            if hdr.get("X-Wiggle-View") == "v1":
                return {"bbox_2d": [150, 150, 210, 210]}, "", 0.05
            if hdr.get("X-Wiggle-View") == "v2":
                return {"bbox_2d": [800, 800, 860, 860]}, "", 0.05
            return {"bbox_2d": [500, 500, 560, 560]}, "", 0.05

        monkeypatch.setattr(g, "_call_json_single_image", _fake_call)
        monkeypatch.setattr(
            g,
            "_report_epipolar_feedback",
            lambda pid, res, ok, tau: feedbacks.append((pid, res, ok, tau)),
        )
        out = g.ground_target_dual_view("black bowl", batch, state, J, tau_epi=0.22)
        return out, calls, feedbacks

    # Case 1: training mode (disable_epipolar_overlay=True) -> exactly 2 clean calls, 0 green-line calls, feedback emitted
    out_train, calls_train, fb_train = _run_case(disable_overlay=True)
    assert len(calls_train) == 2
    pair_ids = {c["headers"]["X-Wiggle-Pair-Id"] for c in calls_train}
    assert len(pair_ids) == 1
    assert {c["headers"]["X-Wiggle-View"] for c in calls_train} == {"v1", "v2"}
    assert all(c["headers"]["X-Wiggle-Record"] == "1" for c in calls_train)
    assert all(c["headers"]["X-Wiggle-Expected-Format"] == "bbox_2d" for c in calls_train)
    assert out_train["epipolar_disambiguated"] is False
    assert out_train["epipolar_consistent"] is False
    assert len(fb_train) == 1
    assert fb_train[0][0] == next(iter(pair_ids))
    assert fb_train[0][1] > 0.22 and fb_train[0][2] is False and fb_train[0][3] == 0.22

    # Case 2: inference mode (disable_epipolar_overlay=False) -> 3rd green-line call explicitly marked X-Wiggle-Record=0
    _, calls_eval, fb_eval = _run_case(disable_overlay=False)
    assert len(calls_eval) == 3
    assert calls_eval[2]["headers"].get("X-Wiggle-Record") == "0"
    assert len(fb_eval) == 1 and fb_eval[0][2] is False


def test_point2d_grounder_held_rotate_and_clearance(monkeypatch: pytest.MonkeyPatch):
    """Verify native point_2d Grounder (single-view, held-crop, 2-point rotate closeup) and >=17cm held clearance."""
    import types as _types
    from wiggle2click.types import TrackingState
    from wiggle2click.vlm import GrounderOnlyBackend

    fake_openai = _types.ModuleType("openai")
    fake_openai.OpenAI = lambda **kw: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    env = SyntheticTabletopEnv(TabletopConfig(seed=13))
    env.reset(ee_pos=np.array([0.0, 0.0, 0.22]), obj_pos=np.array([0.04, -0.02, 0.04]))
    batch = env.read_cameras()
    tcp1, tcp2 = env.project_point_both_views(env.ee_pos)
    state = TrackingState(pixels=np.concatenate([tcp1, tcp2]), visibility=np.ones(4, dtype=np.float64))
    eps = 1e-3
    J = np.zeros((4, 3), dtype=np.float64)
    for k in range(3):
        dp = np.zeros(3)
        dp[k] = eps
        p1p, p2p = env.project_point_both_views(env.ee_pos + dp)
        p1m, p2m = env.project_point_both_views(env.ee_pos - dp)
        J[0:2, k] = (p1p - p1m) / (2 * eps)
        J[2:4, k] = (p2p - p2m) / (2 * eps)

    # 1. Explicit native point_2d Grounder parses Qwen3.5 [{"point_2d": ..., "label": ...}]
    g = GrounderOnlyBackend(
        model="qwen35-9b",
        base_url="http://127.0.0.1:18022/v1",
        temperature=1.0,
        disable_epipolar_overlay=True,
        grounder_format="point_2d",
    )
    assert g.grounder_format == "point_2d"
    p1_obj, p2_obj = env.project_point_both_views(env.obj_pos)
    n1 = [p1_obj[0] * 1000.0 / (batch.shape1[1] - 1), p1_obj[1] * 1000.0 / (batch.shape1[0] - 1)]
    n2 = [p2_obj[0] * 1000.0 / (batch.shape2[1] - 1), p2_obj[1] * 1000.0 / (batch.shape2[0] - 1)]
    seen_calls: list[dict[str, Any]] = []

    def _fake_pt_call(img_rgb, prompt, max_tokens=None, extra_headers=None):
        hdr = dict(extra_headers or {})
        seen_calls.append({"headers": hdr, "prompt": prompt})
        if "fingertip 1" in prompt:
            return [{"point_2d": [320, 480], "label": "fingertip 1"}, {"point_2d": [680, 520], "label": "fingertip 2"}], "", 0.05
        if hdr.get("X-Wiggle-View") in ("v1", "v1_held"):
            return [{"point_2d": n1 if hdr["X-Wiggle-View"] == "v1" else [520, 520], "label": "target"}], "", 0.05
        return [{"point_2d": n2 if hdr.get("X-Wiggle-View") == "v2" else [515, 525], "label": "target"}], "", 0.05

    monkeypatch.setattr(g, "_call_json_single_image", _fake_pt_call)
    out = g.ground_target_dual_view("front rim edge of the black bowl", batch, state, J, tau_epi=0.22)
    assert out["grounder_format"] == "point_2d"
    assert out["bbox_v1"] is None and out["bbox_v2"] is None
    assert out["epipolar_consistent"] is True
    assert np.allclose(out["center_v1_px"], p1_obj, atol=1.0)
    assert np.allclose(out["center_v2_px"], p2_obj, atol=1.0)

    # 2. Rotate 2-point closeup works with bbox_v1=None, center_v1_px=..., native 2-point JSON, and X-Wiggle-Record=0
    p_info = g.ground_pinch_contacts_closeup(
        "tilted wooden block", None, batch, state, J, gripper_width_m=0.08, center_v1_px=out["center_v1_px"]
    )
    assert p_info["pinch_mode"] == "minimal_free_point_2d"
    assert seen_calls[-1]["headers"].get("X-Wiggle-Record") == "0"
    assert float(np.linalg.norm(p_info["pt2_v1_px"] - p_info["pt1_v1_px"])) > 10.0

    # 3. _safe_hover_z keeps >=17cm carry clearance in point_2d mode (dest_height_m=0, _held_height_m=0)
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0)
    agent = WiggleToClickAgent(vlm=g, tracker=tracker, config=WiggleToClickConfig(dof=4, mode="fingertips", enable_self_discovery=False))
    agent.initialize(env)
    agent._gripper_cmd_state = "close"
    monkeypatch.setattr(agent, "_is_holding_object", lambda _e: True)
    hz = agent._safe_hover_z(env, J, np.concatenate([p1_obj, p2_obj]), 0.0, dest_height_m=0.0)
    assert hz >= 0.17, f"Expected >=17cm held clearance in point_2d mode, got {hz}"

    # 4. Held-object offset measurement stays active in point_2d mode (bbox_v1=None fallback circumradius 9cm)
    g_held = g.ground_held_object_dual_view("black bowl", batch, state, J, tau_epi=0.28)
    assert g_held["grounder_format"] == "point_2d" and g_held["bbox_v1"] is None
    d3, meta = agent._measure_held_object_offset(batch, J)
    assert meta is not None and meta["r_bound_cm"] == 9.0


def test_option1_hybrid_grounder_and_pure_air_avoidance(monkeypatch: pytest.MonkeyPatch):
    """Verify Option 1: hybrid bbox_2d (entities) / point_2d (air waypoints), PURE_AIR_SYSTEM_PROMPT, and straight-line click."""
    import types as _types
    from wiggle2click.types import TrackingState
    from wiggle2click.vlm import (
        GrounderOnlyBackend,
        PURE_AIR_SYSTEM_PROMPT,
        PURE_SYSTEM_PROMPT,
        is_air_space_query,
        parse_gui_command,
    )

    # 1. Query routing & air_target parsing
    assert is_air_space_query("empty air well above the opening of the woven basket") is True
    assert is_air_space_query("empty air directly above the current gripper position") is True
    assert is_air_space_query("the orange juice carton") is False
    assert is_air_space_query("the black bowl between the plate and the ramekin") is False

    cmd_air = parse_gui_command(
        '```json\n{"thought": "lift over rim", "action": "click", "air_target": "empty air above the woven basket"}\n```'
    )
    assert cmd_air.action == "click"
    assert cmd_air.target == "empty air above the woven basket"
    assert cmd_air.grounder_mode == "point_2d"

    cmd_air_via_target = parse_gui_command(
        '```json\n{"thought": "lift", "action": "click", "target": "empty air well above the stove"}\n```'
    )
    assert cmd_air_via_target.grounder_mode == "point_2d"

    cmd_ent = parse_gui_command(
        '```json\n{"thought": "grasp bottle", "action": "click", "target": "the salad dressing bottle"}\n```'
    )
    assert cmd_ent.grounder_mode is None

    # 2. Hybrid Grounder routes solid entities -> bbox_2d and air points -> point_2d
    fake_openai = _types.ModuleType("openai")
    fake_openai.OpenAI = lambda **kw: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    env = SyntheticTabletopEnv(TabletopConfig(seed=19))
    env.reset(ee_pos=np.array([0.0, 0.0, 0.22]), obj_pos=np.array([0.04, -0.02, 0.04]))
    batch = env.read_cameras()
    tcp1, tcp2 = env.project_point_both_views(env.ee_pos)
    state = TrackingState(pixels=np.concatenate([tcp1, tcp2]), visibility=np.ones(4, dtype=np.float64))
    eps = 1e-3
    J = np.zeros((4, 3), dtype=np.float64)
    for k in range(3):
        dp = np.zeros(3)
        dp[k] = eps
        p1p, p2p = env.project_point_both_views(env.ee_pos + dp)
        p1m, p2m = env.project_point_both_views(env.ee_pos - dp)
        J[0:2, k] = (p1p - p1m) / (2 * eps)
        J[2:4, k] = (p2p - p2m) / (2 * eps)

    g = GrounderOnlyBackend(
        model="qwen35-9b",
        base_url="http://127.0.0.1:18022/v1",
        temperature=0.5,
        disable_epipolar_overlay=True,
    )
    assert g.grounder_format == "hybrid"
    p1_obj, p2_obj = env.project_point_both_views(env.obj_pos)
    n1 = [p1_obj[0] * 1000.0 / (batch.shape1[1] - 1), p1_obj[1] * 1000.0 / (batch.shape1[0] - 1)]
    n2 = [p2_obj[0] * 1000.0 / (batch.shape2[1] - 1), p2_obj[1] * 1000.0 / (batch.shape2[0] - 1)]

    seen_prompts: list[str] = []

    def _fake_hybrid_call(img_rgb, prompt, max_tokens=None, extra_headers=None):
        seen_prompts.append(prompt)
        hdr = extra_headers or {}
        pt = n1 if hdr.get("X-Wiggle-View") == "v1" else n2
        if "point_2d" in prompt:
            return {"point_2d": pt}, "", 0.05
        return {"bbox_2d": [pt[0] - 20, pt[1] - 20, pt[0] + 20, pt[1] + 20]}, "", 0.05

    monkeypatch.setattr(g, "_call_json_single_image", _fake_hybrid_call)
    out_ent = g.ground_target_dual_view("the salad dressing bottle", batch, state, J, tau_epi=0.22)
    assert out_ent["grounder_format"] == "bbox_2d"
    assert out_ent["bbox_v1"] is not None and out_ent["bbox_v2"] is not None

    out_air = g.ground_target_dual_view(
        "empty air well above the opening of the woven basket", batch, state, J, tau_epi=0.22
    )
    assert out_air["grounder_format"] == "point_2d"
    assert out_air["bbox_v1"] is None and out_air["bbox_v2"] is None

    # 3. WiggleLiberoEnv dynamically switches SYSTEM_PROMPT_TEMPLATE & validates air_target
    _install_pear_shim(monkeypatch)
    mod = _load_wiggle_libero_module()
    WiggleLiberoEnv = mod.WiggleLiberoEnv

    monkeypatch.setenv("WIGGLE_PURE_AIR_AVOIDANCE", "0")
    assert WiggleLiberoEnv.SYSTEM_PROMPT_TEMPLATE == PURE_SYSTEM_PROMPT
    monkeypatch.setenv("WIGGLE_PURE_AIR_AVOIDANCE", "1")
    assert WiggleLiberoEnv.SYSTEM_PROMPT_TEMPLATE == PURE_AIR_SYSTEM_PROMPT
    assert "air_target" in WiggleLiberoEnv.SYSTEM_PROMPT_TEMPLATE
    WiggleLiberoEnv.validate_action({"action": "click", "air_target": "empty air well above the basket"})

    # 4. Pure air avoidance enforces straight-line direct click (no hover arch, ignores z_offset_cm)
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0)
    agent = WiggleToClickAgent(
        vlm=g,
        tracker=tracker,
        config=WiggleToClickConfig(
            dof=4, mode="fingertips", hover_meters=0.0, pure_air_avoidance=True, enable_self_discovery=False
        ),
    )
    agent.initialize(env)
    cmd_test = parse_gui_command(
        '{"action": "click", "air_target": "empty air well above the basket", "approach": "top", "z_offset_cm": 12}'
    )
    outcome, _, _, _, _ = agent.step_turn(env, cmd_test, batch, turn_idx=0, max_turns=8)
    assert cmd_test.approach == "direct"
    assert cmd_test.z_offset_cm == 0.0
    assert outcome.steps_taken > 0


def test_grounder_parse_validation_and_has_epi_false_loophole_closed():
    """Regression test for B300 Step 125-129 collapse:
    1) Proxy validator rejects ```bbox_2d\\n[x1,y1,x2,y2]\\n``` shorthand and schema mismatches;
    2) Trainer _compute_advantage penalizes parse_ok=False (-parse_penalty) even on winning episodes,
       zero-masks innocent valid partner views (parse_ok=True, has_epi=False), and never lets
       has_epi=False bypass epipolar penalties into 0.05x shielding or +2.5x positive reinforcement.
    """
    import logging as _logging
    import re as _re
    import types as _types
    from types import SimpleNamespace
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    patch_txt = (root / "pear_bridge/patches/pear_stateful_hooks.patch").read_text()

    # 1. Extract and execute grounder_proxy.py helpers directly from the patch
    m_gp = _re.search(
        r"diff --git a/pear/agent_loop/grounder_proxy\.py b/pear/agent_loop/grounder_proxy\.py\n.*?@@ -0,0 \+1,\d+ @@\n(.*)",
        patch_txt,
        flags=_re.DOTALL,
    )
    assert m_gp is not None
    gp_src = "\n".join(ln[1:] for ln in m_gp.group(1).splitlines() if ln.startswith("+"))
    # Strip runtime-only pear/verl/aiohttp/PIL imports to test pure validation helpers without verl installed
    helper_end = gp_src.index("def _decode_data_url_image")
    helper_src = "\n".join(
        ln
        for ln in gp_src[:helper_end].splitlines()
        if not ln.startswith(("from aiohttp", "from PIL", "from pear.", "from verl.", "logger ="))
    )
    gp_ns: dict[str, Any] = {}
    exec(helper_src, gp_ns)
    validate = gp_ns["_validate_grounder_response"]
    infer_fmt = gp_ns["_infer_expected_format_from_messages"]

    # Exact Step 125-129 mutant MUST fail validation
    mutant = "```bbox_2d\n[437, 522, 573, 634]\n```"
    assert validate(mutant, "bbox_2d") is False
    assert validate(mutant, "") is False
    assert validate("[437, 522, 573, 634]", "bbox_2d") is False
    assert validate("", "bbox_2d") is False
    # Wrong schema (point_2d returned when bbox_2d requested) MUST fail
    assert validate('{"point_2d": [437, 522]}', "bbox_2d") is False
    # Valid bbox_2d & point_2d JSON forms MUST pass
    assert validate('{"bbox_2d": [437, 522, 573, 634]}', "bbox_2d") is True
    assert validate('```json\n{"bbox_2d": [437, 522, 573, 634]}\n```', "bbox_2d") is True
    assert validate('[{"bbox_2d": [437, 522, 573, 634], "label": "bowl"}]', "bbox_2d") is True
    assert validate('{"point_2d": [437, 522]}', "point_2d") is True
    assert validate('```json\n{"point_2d": [437, 522]}\n```', "point_2d") is True
    # Prompt fallback format inference
    assert infer_fmt([{"role": "user", "content": 'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}'}]) == "bbox_2d"
    assert infer_fmt([{"role": "user", "content": 'Output ONLY JSON: {"point_2d": [x, y]}'}]) == "point_2d"

    # 2. Extract and execute PearTrainer._compute_advantage from trainer.py hunk in patch
    m_tr = _re.search(
        r"(\+    def _compute_advantage\(self, batch: KVBatchMeta, metrics: dict\) -> KVBatchMeta:.*?)\n\+    def _update_actor",
        patch_txt,
        flags=_re.DOTALL,
    )
    assert m_tr is not None
    tr_method_src = "\n".join(ln[1:] for ln in m_tr.group(1).splitlines() if ln.startswith("+"))

    # Minimal numpy-backed Tensor / TensorDict / TransferQueue shim so test runs without torch/verl
    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self.arr = np.asarray(arr, dtype=np.float32)
            self.dtype = self.arr.dtype
            self.device = "cpu"

        def to(self, dtype=None, device=None):
            return self

        def sum(self):
            return self

        def item(self):
            return float(self.arr.sum())

        def clone(self):
            return _FakeTensor(self.arr.copy())

        def __mul__(self, other):
            val = other.arr if isinstance(other, _FakeTensor) else float(other)
            return _FakeTensor(self.arr * val)

        def __rmul__(self, other):
            return self.__mul__(other)

    stored_put: dict[str, Any] = {}

    class _FakeTQ:
        def __init__(self, table: dict[str, dict[str, Any]]):
            self.table = table

        def kv_batch_get(self, keys, partition_id, select_fields):
            return {f: [self.table[k][f] for k in keys] for f in select_fields}

        def kv_batch_put(self, keys, partition_id, fields):
            for k, adv in zip(keys, fields["advantages"]):
                stored_put[k] = float(adv.arr.mean())

    class _FakeTD(dict):
        def __init__(self, data, batch_size=None):
            super().__init__(data)

    fake_torch = _types.ModuleType("torch")
    fake_torch.nested = SimpleNamespace(as_nested_tensor=lambda xs, layout=None: list(xs))  # type: ignore[attr-defined]
    fake_torch.jagged = "jagged"  # type: ignore[attr-defined]

    # Build 2 sessions:
    # - s_win (ep_adv=+1.0): g0 valid v1 partner (parse_ok=True, no epi), g1 mutant v2 (parse_ok=False, no epi),
    #                        g2 consistent valid (parse_ok=True, epi=0.05), g3 epi-violating (parse_ok=True, epi=0.44),
    #                        g4 planner (highest idx=4)
    # - s_lose (ep_adv=-1.0): g0 mutant (parse_ok=False, no epi), g1 consistent valid (parse_ok=True, epi=0.04),
    #                         g2 planner (highest idx=2)
    def _row(adv_val: float, n_tok: int, ef: dict[str, Any]):
        return {
            "advantages": _FakeTensor(np.full(n_tok, adv_val)),
            "returns": _FakeTensor(np.full(n_tok, adv_val)),
            "response_mask": _FakeTensor(np.ones(n_tok)),
            "extra_fields": ef,
        }

    table = {
        "u1_s1_0": _row(+1.0, 20, {"parse_ok": True}),  # innocent v1 whose partner failed -> 0.0
        "u1_s1_1": _row(+1.0, 20, {"parse_ok": False}),  # ```bbox_2d``` mutant in WINNING ep -> -1.0!
        "u1_s1_2": _row(+1.0, 20, {"parse_ok": True, "epipolar_residual": 0.05, "epipolar_consistent": True, "tau_epi": 0.22}),
        "u1_s1_3": _row(+1.0, 20, {"parse_ok": True, "epipolar_residual": 0.44, "epipolar_consistent": False, "tau_epi": 0.22}),
        "u1_s1_4": _row(+1.0, 200, {"role": "planner"}),
        "u1_s2_0": _row(-1.0, 20, {"parse_ok": False}),  # ```bbox_2d``` mutant in LOSING ep -> -1.0 (NOT -0.05!)
        "u1_s2_1": _row(-1.0, 20, {"parse_ok": True, "epipolar_residual": 0.04, "epipolar_consistent": True, "tau_epi": 0.22}),
        "u1_s2_2": _row(-1.0, 200, {"role": "planner"}),
    }

    class _BaseTrainer:
        def _compute_advantage(self, batch, metrics):
            return batch

    tr_ns: dict[str, Any] = {
        "Any": Any,
        "KVBatchMeta": Any,
        "TensorDict": _FakeTD,
        "tq": _FakeTQ(table),
        "logger": _logging.getLogger("test_trainer"),
        "_BaseTrainer": _BaseTrainer,
    }
    cls_src = "class _PatchedTrainer(_BaseTrainer):\n" + tr_method_src + "\n"
    exec(cls_src, tr_ns)

    trainer = tr_ns["_PatchedTrainer"]()
    trainer._joint_grounder_enabled = True
    trainer._grounder_adv_scale = 2.5
    trainer._grounder_epi_gating = True
    trainer._grounder_neg_consistent_scale = 0.05
    trainer._grounder_epi_penalty = 0.65
    trainer._grounder_parse_penalty = 1.0
    trainer._grounder_epi_tau = 0.22
    trainer._grounder_adv_mean_cap = 0.0

    batch_meta = SimpleNamespace(
        keys=list(table.keys()),
        tags=[{} for _ in table],
        partition_id="train",
    )
    metrics: dict[str, float] = {}
    orig_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        trainer._compute_advantage(batch_meta, metrics)
    finally:
        if orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = orig_torch

    # 1. Mutant in WINNING episode MUST be penalized -1.0 (never +2.5!)
    assert abs(stored_put["u1_s1_1"] - (-1.0)) < 1e-6
    # 2. Mutant in LOSING episode MUST be penalized -1.0 (never -0.05 shielded!)
    assert abs(stored_put["u1_s2_0"] - (-1.0)) < 1e-6
    # 3. Innocent valid partner view (parse_ok=True, no epi) MUST be zero-masked 0.0
    assert abs(stored_put["u1_s1_0"] - 0.0) < 1e-6
    # 4. Consistent losing view still gets 0.05x protection
    assert abs(stored_put["u1_s2_1"] - (-0.05)) < 1e-6
    # 5. Epipolar-violating view in winning episode gets -p_epi = -0.65 * (0.22/0.22) = -0.65
    assert abs(stored_put["u1_s1_3"] - (-0.65)) < 1e-6
    # 6. Consistent winning view stays positive (+2.5, since mean raw adv = (-1-1-0.65-0.05+2.5)/6 = -0.033 <= 0.0)
    assert abs(stored_put["u1_s1_2"] - 2.5) < 1e-6
    # 7. Telemetry accurately counts parse failures and untagged valid views
    assert metrics["training/joint_grounder/parse_failed_subtrajs"] == 2.0
    assert metrics["training/joint_grounder/untagged_valid_subtrajs"] == 1.0
    assert metrics["training/joint_grounder/epi_tagged_subtrajs"] == 3.0
    assert abs(metrics["training/joint_grounder/parse_fail_rate"] - (2.0 / 6.0)) < 1e-6
    assert abs(metrics["training/joint_grounder/epi_tagged_rate"] - 0.5) < 1e-6
    assert metrics["training/joint_grounder/mean_grounder_adv"] <= 0.0

    # 8. Also verify adv_mean_cap=0.0 actively damps positive Grounder advantages when batch raw mean > 0
    stored_put.clear()
    table_pos = {
        "u2_s1_0": _row(+1.0, 20, {"parse_ok": True, "epipolar_residual": 0.04, "epipolar_consistent": True, "tau_epi": 0.22}),
        "u2_s1_1": _row(+1.0, 20, {"parse_ok": True, "epipolar_residual": 0.05, "epipolar_consistent": True, "tau_epi": 0.22}),
        "u2_s1_2": _row(+1.0, 20, {"parse_ok": False}),  # -1.0
        "u2_s1_3": _row(+1.0, 200, {"role": "planner"}),
    }
    tr_ns["tq"].table = table_pos
    bm2 = SimpleNamespace(keys=list(table_pos.keys()), tags=[{} for _ in table_pos], partition_id="train")
    m2: dict[str, float] = {}
    sys.modules["torch"] = fake_torch
    try:
        trainer._compute_advantage(bm2, m2)
    finally:
        if orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = orig_torch
    # sum_pos=5.0, sum_nonpos=-1.0 -> target_sum=0.0 -> pos_cap_scale = 1.0/5.0 = 0.20 -> pos advs = 0.50, mean_adv = 0.0
    assert abs(m2["training/joint_grounder/pos_cap_scale"] - 0.20) < 1e-6
    assert abs(stored_put["u2_s1_0"] - 0.50) < 1e-6
    assert abs(stored_put["u2_s1_2"] - (-1.0)) < 1e-6
    assert abs(m2["training/joint_grounder/mean_grounder_adv"] - 0.0) < 1e-6


def test_unified_sft_then_rl_8xb300_script_wiring():
    """Verify run_sft_then_rl_8xb300.sh & install_pear_bridge.sh syntax and critical SFT->RL handoff defaults."""
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    sft_rl_script = repo_root / "pear_bridge" / "recipes" / "run_sft_then_rl_8xb300.sh"
    install_script = repo_root / "scripts" / "install_pear_bridge.sh"
    handoff_doc = repo_root / "docs" / "B300_CLUSTER_AGENT_HANDOFF_SFT_RL.md"

    for sh in (sft_rl_script, install_script):
        res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed for {sh}: {res.stderr}"

    text = sft_rl_script.read_text(encoding="utf-8")
    # Stage 1: Full-Pool Full-Param SFT, 2 epochs, save every 0.5 epoch
    assert "SFT_TRAIN_MODE=${SFT_TRAIN_MODE:-full}" in text
    assert "SFT_USE_ALL_POOL=${SFT_USE_ALL_POOL:-1}" in text
    assert "--use-all-pool" in text
    assert "SFT_EPOCHS=${SFT_EPOCHS:-2}" in text
    assert "SFT_SAVE_EVERY_EPOCHS=${SFT_SAVE_EVERY_EPOCHS:-0.5}" in text
    assert "SFT_LR=${SFT_LR:-1e-5}" in text
    # Stage 2: Latest fixed Phase B.1 Pure-Air RL from epoch_2.0 for 300 steps
    assert "RL_INIT_TAG=${RL_INIT_TAG:-epoch_${SFT_EPOCHS}.0}" in text
    assert "RL_STEPS=${RL_STEPS:-300}" in text
    assert "RL_BATCH=${RL_BATCH:-32}" in text
    assert "RL_ACTOR_LR=${RL_ACTOR_LR:-2e-6}" in text
    assert "libero_4suite_all.json" in text
    assert "WIGGLE_PURE_AIR_AVOIDANCE=${WIGGLE_PURE_AIR_AVOIDANCE:-1}" in text
    assert "WIGGLE_SHAPED_SUCCESS_REWARD=${WIGGLE_SHAPED_SUCCESS_REWARD:-1}" in text
    assert "WIGGLE_STATELESS_PLANNER=${WIGGLE_STATELESS_PLANNER:-1}" in text
    assert "WIGGLE_ADAPTIVE_SAMPLING=${WIGGLE_ADAPTIVE_SAMPLING:-0}" in text
    assert "WIGGLE_MAX_TURNS=${WIGGLE_MAX_TURNS:-24}" in text
    assert "ROLLOUT_TEMP=${ROLLOUT_TEMP:-1.0}" in text
    assert "RL_ACTOR_ENTROPY_COEFF=${RL_ACTOR_ENTROPY_COEFF:-0.0}" in text
    assert "RL_ACTOR_USE_KL_LOSS=${RL_ACTOR_USE_KL_LOSS:-True}" in text
    assert "RL_ACTOR_KL_LOSS_COEFF=${RL_ACTOR_KL_LOSS_COEFF:-0.002}" in text
    assert "WIGGLE_GROUNDER_PARSE_PENALTY=${WIGGLE_GROUNDER_PARSE_PENALTY:-1.0}" in text
    assert "WIGGLE_GROUNDER_ADV_MEAN_CAP=${WIGGLE_GROUNDER_ADV_MEAN_CAP:-0.0}" in text
    assert 'bash "$SCRIPT_DIR/run_8xb300.sh"' in text

    b300_txt = (repo_root / "pear_bridge" / "recipes" / "run_8xb300.sh").read_text(encoding="utf-8")
    assert "BATCH=${BATCH:-32}" in b300_txt
    assert "export ACTOR_LR=${ACTOR_LR:-2e-6}" in b300_txt
    assert "export ACTOR_USE_KL_LOSS=${ACTOR_USE_KL_LOSS:-True}" in b300_txt
    assert "export ACTOR_KL_LOSS_COEFF=${ACTOR_KL_LOSS_COEFF:-0.002}" in b300_txt

    # Handoff doc exists and documents all 4 SFT checkpoints + 300 RL steps
    doc_txt = handoff_doc.read_text(encoding="utf-8")
    for tok in ("epoch_0.5", "epoch_1.0", "epoch_1.5", "epoch_2.0", "300", "run_sft_then_rl_8xb300.sh", "parse_fail_rate"):
        assert tok in doc_txt


def test_stateless_planner_patch_hooks_and_role_routing():
    """Verify Option 1 (WIGGLE_STATELESS_PLANNER=1) patch hooks keep Planner turns single-turn,
    guard validation against multi-output double-counting, and execute patched _compute_advantage
    to prove earlier stateless Planner turns keep raw GRPO advantage untouched."""
    import logging as _logging
    import re as _re
    import types as _types
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    patch_txt = (root / "pear_bridge/patches/pear_stateful_hooks.patch").read_text()

    # 1. AgentLoop stateless single-turn hooks
    assert "WIGGLE_STATELESS_PLANNER" in patch_txt
    assert "def _snapshot_stateless_turn(" in patch_txt
    assert "self._planner_turn_outputs" in patch_txt
    assert 'record["planner_subtrajs"]' in patch_txt
    assert "np.zeros((0, topk), dtype=np.int32)" in patch_txt
    assert "if record_subtrajs:" in patch_txt
    assert "return [*sub_outputs, output]" in patch_txt

    # 2. PearTrainer role-based classification alongside 57f2741 4-quadrant parse_ok gating
    assert 'getattr(self, "_stateless_planner_enabled", False)' in patch_txt
    assert 'select_cols = ["advantages", "returns", "response_mask", "extra_fields"]' in patch_txt
    assert 'role == "grounder" or (role is None and idx < max_idx_by_session[sess])' in patch_txt
    assert "parse_ok = True if parse_ok_raw is None else bool(parse_ok_raw)" in patch_txt

    # 3. Execute ACTUAL patched _compute_advantage with 2 Grounder subtrajs + 3 Stateless Planner turns in ONE session!
    m = _re.search(
        r"(\+    def _compute_advantage\(self, batch: KVBatchMeta, metrics: dict\) -> KVBatchMeta:.*?)\n\+    def _update_actor\(",
        patch_txt,
        flags=_re.DOTALL,
    )
    assert m is not None
    tr_method_src = "\n".join(ln[1:] for ln in m.group(1).splitlines() if ln.startswith("+"))

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float64)
            self.dtype = "float64"
            self.device = "cpu"

        def to(self, **kw):
            return self

        def sum(self):
            return SimpleNamespace(item=lambda: float(self.arr.sum()))

        def clone(self):
            return _FakeTensor(self.arr.copy())

        def __mul__(self, other):
            return _FakeTensor(self.arr * (other.arr if isinstance(other, _FakeTensor) else float(other)))

        __rmul__ = __mul__

    stored_put: dict[str, float] = {}

    class _FakeTQ:
        def __init__(self, tbl):
            self.table = tbl

        def kv_batch_get(self, keys, partition_id, select_fields):
            return {f: [self.table[k][f] for k in keys] for f in select_fields}

        def kv_batch_put(self, keys, partition_id, fields):
            for k, adv in zip(keys, fields["advantages"]):
                stored_put[k] = float(adv.arr.mean())

    class _FakeTD(dict):
        def __init__(self, data, batch_size=None):
            super().__init__(data)

    fake_torch = _types.ModuleType("torch")
    fake_torch.nested = SimpleNamespace(as_nested_tensor=lambda xs, layout=None: list(xs))  # type: ignore[attr-defined]
    fake_torch.jagged = "jagged"  # type: ignore[attr-defined]

    def _row(adv_val: float, n_tok: int, ef: dict[str, Any]):
        return {
            "advantages": _FakeTensor(np.full(n_tok, adv_val)),
            "returns": _FakeTensor(np.full(n_tok, adv_val)),
            "response_mask": _FakeTensor(np.ones(n_tok)),
            "extra_fields": ef,
        }

    # Session u1_s1: 2 grounders (idx 0,1) + 3 stateless planner turns (idx 2,3,4)!
    table = {
        "u1_s1_0": _row(+1.0, 20, {"role": "grounder", "parse_ok": True, "epipolar_residual": 0.05, "epipolar_consistent": True, "tau_epi": 0.22}),
        "u1_s1_1": _row(+1.0, 20, {"role": "grounder", "parse_ok": False}),
        "u1_s1_2": _row(+1.0, 120, {"role": "planner", "planner_turn": 1}),
        "u1_s1_3": _row(+1.0, 130, {"role": "planner", "planner_turn": 2}),
        "u1_s1_4": _row(+1.0, 140, {"role": "planner", "planner_turn": 3}),
    }

    class _BaseTrainer:
        def _compute_advantage(self, batch, metrics):
            return batch

    tr_ns: dict[str, Any] = {
        "Any": Any,
        "KVBatchMeta": Any,
        "TensorDict": _FakeTD,
        "tq": _FakeTQ(table),
        "logger": _logging.getLogger("test_stateless_trainer"),
        "_BaseTrainer": _BaseTrainer,
    }
    exec("class _PatchedTrainer(_BaseTrainer):\n" + tr_method_src + "\n", tr_ns)

    trainer = tr_ns["_PatchedTrainer"]()
    trainer._joint_grounder_enabled = True
    trainer._stateless_planner_enabled = True
    trainer._grounder_adv_scale = 2.5
    trainer._grounder_epi_gating = True
    trainer._grounder_neg_consistent_scale = 0.05
    trainer._grounder_epi_penalty = 0.65
    trainer._grounder_parse_penalty = 1.0
    trainer._grounder_epi_tau = 0.22
    trainer._grounder_adv_mean_cap = 0.0

    batch_meta = SimpleNamespace(keys=list(table.keys()), tags=[{} for _ in table], partition_id="train")
    metrics: dict[str, float] = {}
    orig_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        trainer._compute_advantage(batch_meta, metrics)
    finally:
        if orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = orig_torch

    # ONLY the 2 grounder subtrajs are modified; ALL 3 stateless Planner turns (idx 2, 3, 4) are untouched!
    assert set(stored_put.keys()) == {"u1_s1_0", "u1_s1_1"}
    assert stored_put["u1_s1_1"] == pytest.approx(-1.0)
    assert metrics["training/joint_grounder/planner_trajs"] == 3.0
    assert metrics["training/joint_grounder/planner_tokens"] == 390.0
    assert metrics["training/joint_grounder/grounder_subtrajs"] == 2.0


def test_fast_grpo_advantage_single_pass_and_parity():
    """Verify fast single-pass vectorized jagged GRPO advantage matches fallback + GRPO math identically
    while performing only 1 kv_batch_get (4 fields) + 1 kv_batch_put and zero jagged[i] indexing."""
    import logging as _logging
    import re as _re
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    if not hasattr(torch.nested, "nested_tensor_from_jagged"):
        pytest.skip("PyTorch jagged nested tensor support not available")

    root = Path(__file__).resolve().parents[1]
    patch_txt = (root / "pear_bridge" / "patches" / "pear_stateful_hooks.patch").read_text(encoding="utf-8")
    assert "def _compute_advantage_fast_grpo(" in patch_txt
    assert "def _can_use_fast_grpo_adv(" in patch_txt
    assert "torch.nested.nested_tensor_from_jagged(" in patch_txt

    m = _re.search(
        r"(\+    def _compute_advantage\(self, batch: KVBatchMeta, metrics: dict\) -> KVBatchMeta:.*?)\n\+    def _update_actor\(",
        patch_txt,
        flags=_re.DOTALL,
    )
    assert m is not None
    tr_method_src = "\n".join(ln[1:] for ln in m.group(1).splitlines() if ln.startswith("+"))

    class _MockTD(dict):
        def __init__(self, data, batch_size=None):
            super().__init__(data)
            self.batch_size = batch_size

    rows = [
        ("u1_s0_0", "u1", [1] * 18, 0.0, {"role": "grounder", "parse_ok": True, "epipolar_residual": 0.05, "epipolar_consistent": True, "tau_epi": 0.22}, False),
        ("u1_s0_1", "u1", [1] * 20, 0.0, {"role": "grounder", "parse_ok": False}, False),
        ("u1_s0_2", "u1", [1] * 16, 0.0, {"parse_ok": True}, False),
        ("u1_s0_3", "u1", [1] * 22, 0.0, {"role": "grounder", "parse_ok": True, "epipolar_residual": 0.44, "epipolar_consistent": False, "tau_epi": 0.22}, False),
        ("u1_s0_4", "u1", [1, 1, 0, 1, 1], 0.0, {"role": "planner", "planner_turn": 1}, False),
        ("u1_s0_5", "u1", [1] * 40, 1.0, {"role": "planner", "planner_turn": 2}, False),
        ("u1_s1_0", "u1", [1] * 15, 0.0, {"role": "grounder", "parse_ok": True, "epipolar_residual": 0.04, "epipolar_consistent": True, "tau_epi": 0.22}, False),
        ("u1_s1_1", "u1", [1] * 30, 0.0, {"role": "planner", "planner_turn": 1}, False),
        ("u2_s0_0", "u2", [1] * 12, 0.75, {"role": "planner", "planner_turn": 1}, False),
        ("pad0_0_0", "pad0", [0], 0.0, {}, True),
    ]
    keys = [r[0] for r in rows]
    tags = [{"is_padding": r[5]} for r in rows]
    masks = torch.nested.as_nested_tensor([torch.tensor(r[2], dtype=torch.int64) for r in rows], layout=torch.jagged)
    rm_list = []
    for r in rows:
        t = torch.zeros(len(r[2]), dtype=torch.float32)
        if r[3] != 0.0:
            t[-1] = r[3]
        rm_list.append(t)
    rm_scores = torch.nested.as_nested_tensor(rm_list, layout=torch.jagged)

    class _SimpleTQ:
        def __init__(self):
            self.store: dict[str, Any] = {
                "uid": [r[1] for r in rows],
                "response_mask": masks,
                "rm_scores": rm_scores,
                "extra_fields": [r[4] for r in rows],
            }
            self.get_calls: list[list[str]] = []
            self.put_calls: list[tuple[int, list[str]]] = []

        def kv_batch_get(self, keys, partition_id, select_fields):
            self.get_calls.append(list(select_fields))
            return _MockTD({f: self.store[f] for f in select_fields if f in self.store}, batch_size=len(keys))

        def kv_batch_put(self, keys, partition_id, fields):
            self.put_calls.append((len(keys), list(fields.keys())))
            for k, v in fields.items():
                self.store[k] = v
            return SimpleNamespace(keys=keys, tags=tags, partition_id=partition_id, fields=list(self.store.keys()))

    class _BaseFailIfCalled:
        def _compute_advantage(self, batch, metrics):
            raise AssertionError("super()._compute_advantage should be bypassed in fast GRPO path")

    tq_fast = _SimpleTQ()
    tr_ns: dict[str, Any] = {
        "Any": Any,
        "KVBatchMeta": Any,
        "TensorDict": _MockTD,
        "tq": tq_fast,
        "logger": _logging.getLogger("test_fast_grpo"),
        "_BaseTrainer": _BaseFailIfCalled,
    }
    exec("class _PatchedTrainer(_BaseTrainer):\n" + tr_method_src + "\n", tr_ns)

    trainer = tr_ns["_PatchedTrainer"]()
    # Match Hydra's attribute and mapping access in the production GRPO gate.
    from omegaconf import OmegaConf
    trainer.config = OmegaConf.create({"algorithm": {
        "adv_estimator": "grpo", "use_kl_in_reward": False,
        "norm_adv_by_std_in_grpo": True, "rollout_correction": {"bypass_mode": True},
    }})
    trainer._joint_grounder_enabled = True
    trainer._stateless_planner_enabled = True
    trainer._grounder_adv_scale = 2.5
    trainer._grounder_epi_gating = True
    trainer._grounder_neg_consistent_scale = 0.05
    trainer._grounder_epi_penalty = 0.65
    trainer._grounder_parse_penalty = 1.0
    trainer._grounder_epi_tau = 0.22
    trainer._grounder_adv_mean_cap = 0.0

    # Verify gating switches off cleanly when use_kl_in_reward=True or non-GRPO or non-bypass
    assert trainer._can_use_fast_grpo_adv() is True
    trainer.config.algorithm["use_kl_in_reward"] = True
    assert trainer._can_use_fast_grpo_adv() is False
    trainer.config.algorithm["use_kl_in_reward"] = False
    trainer.config.algorithm["rollout_correction"] = {"bypass_mode": False}
    assert trainer._can_use_fast_grpo_adv() is False
    trainer.config.algorithm["rollout_correction"] = {"bypass_mode": True}
    assert trainer._can_use_fast_grpo_adv() is True

    batch_meta = SimpleNamespace(keys=keys, tags=tags, partition_id="train")
    metrics: dict[str, float] = {}
    trainer._compute_advantage(batch_meta, metrics)

    # Single TQ round-trip fetching ONLY 4 lightweight fields
    assert tq_fast.get_calls == [["uid", "response_mask", "rm_scores", "extra_fields"]]
    assert len(tq_fast.put_calls) == 1
    assert set(tq_fast.put_calls[0][1]) == {"advantages", "returns"}

    # Verify exact analytical GRPO & 4-quadrant Grounder values
    adv_rows = tq_fast.store["advantages"].unbind()
    ret_rows = tq_fast.store["returns"].unbind()
    assert tq_fast.store["advantages"]._min_seqlen == 1
    assert tq_fast.store["advantages"]._max_seqlen == 40
    # u1 group rewards [1.0, 0.0]: mean=0.5, std=sqrt(0.5)=0.70710678 => ep_adv = +/- 0.5 / (0.70710678 + 1e-6)
    std_u1 = float(torch.std(torch.tensor([1.0, 0.0], dtype=torch.float32)).item())
    ep_pos = 0.5 / (std_u1 + 1e-6)
    ep_neg = -0.5 / (std_u1 + 1e-6)
    # Planner turns in u1_s0 (incl. internal 0 mask at index 2) and u1_s1 keep raw GRPO advantage
    assert torch.allclose(adv_rows[4], torch.tensor([ep_pos, ep_pos, 0.0, ep_pos, ep_pos], dtype=torch.float32), atol=1e-5)
    assert torch.allclose(adv_rows[5], torch.full((40,), ep_pos, dtype=torch.float32), atol=1e-5)
    assert torch.allclose(adv_rows[7], torch.full((30,), ep_neg, dtype=torch.float32), atol=1e-5)
    # u2 single-session group (len==1 => mean=0.0, std=1.0 => adv = 0.75 / (1.0 + 1e-6))
    assert torch.allclose(adv_rows[8], torch.full((12,), 0.75 / (1.0 + 1e-6), dtype=torch.float32), atol=1e-5)
    # Grounder quadrants: parse_ok=False => -1.0; untagged valid => 0.0; epi viol => -0.65; padding => 0.0
    assert float(adv_rows[1][0].item()) == pytest.approx(-1.0, abs=1e-5)
    assert float(adv_rows[2][0].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(adv_rows[3][0].item()) == pytest.approx(-0.65, abs=1e-5)
    assert float(adv_rows[6][0].item()) == pytest.approx(0.05 * ep_neg, abs=1e-5)
    assert float(adv_rows[9][0].item()) == pytest.approx(0.0, abs=1e-6)
    assert metrics["training/joint_grounder/mean_grounder_adv"] == pytest.approx(0.0, abs=1e-5)
    for a, r in zip(adv_rows, ret_rows):
        assert torch.equal(a, r)


def test_multinode_2x8xb300_proxy_sam2_and_scripts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Verify multi-node 2x8xB300 support: JointGrounderProxy IP auto-bind/advertise, VLM trust_env=False
    proxy bypass, node-local SAM2 round-robin counter, 0.5 CPU SERVER_RESOURCES, and 2x8xB300 scripts."""
    from collections import Counter
    import os as _os
    import re as _re
    import types as _types

    root = Path(__file__).resolve().parents[1]
    for sh in (
        root / "pear_bridge/recipes/start_ray_multinode_b300.sh",
        root / "pear_bridge/recipes/run_2x8xb300.sh",
        root / "pear_bridge/recipes/run_8xb300.sh",
    ):
        assert sh.exists(), f"Missing script {sh}"
        p = subprocess.run(["bash", "-n", str(sh)], text=True, capture_output=True)
        assert p.returncode == 0, f"bash -n failed on {sh}: {p.stderr}"

    # 1. Verify JointGrounderProxy._resolve_bind_and_advertise_hosts on single-node vs multi-node Ray
    patch_txt = (root / "pear_bridge/patches/pear_stateful_hooks.patch").read_text(encoding="utf-8")
    m = _re.search(
        r"(\+    @staticmethod\n\+    def _resolve_bind_and_advertise_hosts\(\).*?)\n\+    async def _start\(",
        patch_txt,
        flags=_re.DOTALL,
    )
    assert m is not None, "_resolve_bind_and_advertise_hosts missing from pear_stateful_hooks.patch"
    helper_src = "\n".join(ln[1:] for ln in m.group(1).splitlines() if ln.startswith("+"))
    ns: dict[str, Any] = {"os": _os}
    exec("class _ProxyHelper:\n" + helper_src + "\n", ns)
    resolve_fn = ns["_ProxyHelper"]._resolve_bind_and_advertise_hosts

    # 1a. Single-node (1 alive Ray node) -> 127.0.0.1 / 127.0.0.1
    fake_ray = _types.ModuleType("ray")
    fake_ray.is_initialized = lambda: True  # type: ignore[attr-defined]
    fake_ray.nodes = lambda: [{"Alive": True, "NodeManagerAddress": "10.20.30.40"}]  # type: ignore[attr-defined]
    fake_ray.util = _types.SimpleNamespace(get_node_ip_address=lambda: "10.20.30.40")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.delenv("WIGGLE_GROUNDER_PROXY_HOST", raising=False)
    monkeypatch.delenv("WIGGLE_GROUNDER_PROXY_ADVERTISE_HOST", raising=False)
    assert resolve_fn() == ("127.0.0.1", "127.0.0.1")

    # 1b. Multi-node (2 alive Ray nodes, auto) -> 0.0.0.0 / Ray node IP
    fake_ray.nodes = lambda: [  # type: ignore[attr-defined]
        {"Alive": True, "NodeManagerAddress": "10.20.30.40"},
        {"Alive": True, "NodeManagerAddress": "10.20.30.41"},
    ]
    monkeypatch.setenv("WIGGLE_GROUNDER_PROXY_HOST", "auto")
    assert resolve_fn() == ("0.0.0.0", "10.20.30.40")

    # 1c. Explicit bind & advertise overrides
    monkeypatch.setenv("WIGGLE_GROUNDER_PROXY_HOST", "0.0.0.0")
    monkeypatch.setenv("WIGGLE_GROUNDER_PROXY_ADVERTISE_HOST", "10.99.88.77")
    assert resolve_fn() == ("0.0.0.0", "10.99.88.77")

    # 2. Verify GrounderOnlyBackend.set_joint_grounder bypasses HTTP_PROXY via httpx(trust_env=False)
    from wiggle2click.vlm import GrounderOnlyBackend

    created_clients: list[dict[str, Any]] = []
    closed_http: list[bool] = []

    class _DummyHttpxClient:
        def __init__(self, **kw):
            self.kw = kw

        def close(self):
            closed_http.append(True)

    class _DummyOpenAI:
        def __init__(self, **kw):
            created_clients.append(kw)

    fake_openai = _types.ModuleType("openai")
    fake_openai.OpenAI = _DummyOpenAI  # type: ignore[attr-defined]
    fake_httpx = _types.ModuleType("httpx")
    fake_httpx.Client = _DummyHttpxClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    g = GrounderOnlyBackend(model="qwen35-9b", base_url="http://127.0.0.1:18100/v1", temperature=1.0)
    g.set_joint_grounder("http://10.20.30.40:45678/v1", "ep-1")
    assert created_clients[-1]["base_url"] == "http://10.20.30.40:45678/v1"
    assert created_clients[-1]["http_client"].kw["trust_env"] is False
    # Switching to another worker's proxy closes old httpx client cleanly
    g.set_joint_grounder("http://10.20.30.41:45679/v1", "ep-2")
    assert len(closed_http) == 1
    assert created_clients[-1]["base_url"] == "http://10.20.30.41:45679/v1"

    # 3. Verify WiggleLiberoEnv uses 0.5 CPU slots, node-local SAM2 RR counter (never on shared log_dir), and local EGL cache
    _install_pear_shim(monkeypatch)
    ServerContext = sys.modules["pear.sim.schemas"].ServerContext
    mod = _load_wiggle_libero_module()
    WiggleLiberoEnv = mod.WiggleLiberoEnv
    assert WiggleLiberoEnv.SERVER_RESOURCES == {"num_cpus": 0.5, "resources": {"wiggle_libero": 1}}

    shared_sim_dir = tmp_path / "shared_sim"
    local_rr_dir = tmp_path / "local_rr"
    monkeypatch.setenv("WIGGLE_SAM2_RR_DIR", str(local_rr_dir))
    picked = [
        WiggleLiberoEnv._pick_sam2_gpu(
            "0,1,2,3,4,5,6,7",
            ServerContext(config={}, log_dir=shared_sim_dir / f"worker_{i:02d}", gpu_ids=[], log=None),
        )
        for i in range(16)
    ]
    assert Counter(picked) == {str(i): 2 for i in range(8)}
    assert not (shared_sim_dir / ".sam2_gpu_rr").exists()
    assert any(p.name.startswith(".wiggle_sam2_gpu_rr_") for p in local_rr_dir.iterdir())

    # 4. Verify 2x8xB300 recipe defaults & run_8xb300 multi-node wiring
    r2 = (root / "pear_bridge/recipes/run_2x8xb300.sh").read_text(encoding="utf-8")
    r1 = (root / "pear_bridge/recipes/run_8xb300.sh").read_text(encoding="utf-8")
    assert "HYBRID_ENGINE=0" in r2
    assert "FSDP_SIZE=${FSDP_SIZE:-$((TRAINER_NNODES * TRAINER_GPUS_PER_NODE))}" in r2
    assert "ACTOR_LR=${ACTOR_LR:-3e-6}" in r2
    assert "BATCH=${BATCH:-32}" in r2
    assert "ACTOR_USE_KL_LOSS=${ACTOR_USE_KL_LOSS:-True}" in r2
    assert "ACTOR_KL_LOSS_COEFF=${ACTOR_KL_LOSS_COEFF:-0.002}" in r2
    assert "WIGGLE_PURE_AIR_AVOIDANCE=${WIGGLE_PURE_AIR_AVOIDANCE:-1}" in r2
    assert "WIGGLE_ADAPTIVE_SAMPLING=${WIGGLE_ADAPTIVE_SAMPLING:-0}" in r2
    assert "WIGGLE_GROUNDER_PROXY_HOST=${WIGGLE_GROUNDER_PROXY_HOST:-0.0.0.0}" in r2
    assert "libero_4suite_all.json" in r2
    assert "TOTAL_ROLLOUT_REPLICAS=$((ROLLOUT_NNODES * ROLLOUT_GPUS_PER_NODE))" in r1
    assert "TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$LOCAL_DIR/inductor}" in r1
    assert "TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$LOCAL_DIR/triton}" in r1







def test_calibrated_semantic_profile(monkeypatch):
    _install_pear_shim(monkeypatch)
    mod = _load_wiggle_libero_module()
    monkeypatch.setenv("WIGGLE_HARNESS","semantic_click")
    monkeypatch.setenv("WIGGLE_JOINT_GROUNDER","0")
    cls = mod.WiggleLiberoEnv
    env = cls(suite="libero_goal", task_id=0, trial_id=0)
    assert env.tracker_type == "calibrated" and env.pure_air_avoidance
    cls.validate_action({"action":"click","grounder_mode":"air","target":"above the top drawer"})
    with pytest.raises(mod.InvalidAction):
        cls.validate_action({"action":"click","view1":[10,20],"view2":[20,30]})
    monkeypatch.setenv("WIGGLE_JOINT_GROUNDER","1")
    with pytest.raises(ValueError,match="per-view"):
        cls(suite="libero_goal",task_id=0,trial_id=0)
