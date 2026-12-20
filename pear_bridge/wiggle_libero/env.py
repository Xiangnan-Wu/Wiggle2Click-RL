"""Wiggle-to-Click (v9.8.5b) StatefulEnv family for mit-han-lab/pear asynchronous GRPO.

Key design choices:
- 100% Train-Eval Identical & Zero-Privileged-Info: runs the EXACT same pure-RGB self-discovery,
  active Jacobian micro-probing, and Action-Guided `SAM2HandMaskTracker(rigid_3pt_guard=True)`
  during RL rollouts as in zero-shot LIBERO evaluation and real Franka deployment.
- Inherits PEAR's `StatefulEnv` with `REUSE_PROCESS = True` so each warm worker process loads
  SAM 2.1 Hiera-Large ONCE (~2.2 GB VRAM), keeps it hot across episodes, and only resets the
  MuJoCo scene between episodes (hardware GPU EGL rendering on the same GPU).
- Pixel-identical to `scripts/eval_libero_true_cua.py`: 512x512 right-side-up `agentview` +
  `sideview` (with floor-arena sideview height fix), 256x256 `robot0_eye_in_hand` wrist view,
  unmodified LIBERO task language, and 16-turn default horizon.
- Phase A default: Multi-View Thinking Planner (trained via PEAR GRPO) + Frozen Single-View
  Non-Thinking Grounder (`GrounderOnlyBackend`).
- Phase B ready: logs Grounder-resolved `view1`/`view2` coords on every step for free B2 SFT
  distillation, exposes `WiggleLiberoDirectEnv` for pure-coordinate RL, and supports `WildCamWrapper`.
"""

from __future__ import annotations

import os

os.environ.setdefault("__GL_SHADER_DISK_CACHE_PATH", f"/tmp/nvidia-glcache-{os.getuid()}")

from collections import OrderedDict
from dataclasses import asdict
import functools
import gc
import hashlib
import json
import logging
import socket
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from pear.agent_loop.protocol import InvalidAction
from pear.sim.env import EpisodeLost, StatefulEnv
from pear.sim.process import SimulatorProcess
from pear.sim.schemas import EnvResult, ServerContext

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.geometry import ProbeConfig
from wiggle2click.planner_format import planner_format_mode
from wiggle2click.servo import BroydenServoConfig
from wiggle2click.types import CameraBatch, GUICommand
from wiggle2click.vlm import (
    BaseGUIAgent,
    GrounderOnlyBackend,
    PURE_AIR_SYSTEM_PROMPT,
    PURE_RL_DIRECT_COORDS_SYSTEM_PROMPT,
    PURE_SYSTEM_PROMPT,
    gui_command_from_action,
    parse_gui_command,
    render_cursor_overlay_views,
)


def _semantic_click():
    return os.environ.get("WIGGLE_HARNESS", "").strip().lower() == "semantic_click"


class _WiggleSystemPromptDescriptor:
    """Dynamically pick PURE_AIR_SYSTEM_PROMPT when WIGGLE_PURE_AIR_AVOIDANCE=1, else PURE_SYSTEM_PROMPT."""

    def __get__(self, instance: Any, owner: Any = None) -> str:
        if _semantic_click():
            from wiggle2click.semantic import SYS
            return SYS
        if os.environ.get("WIGGLE_PURE_AIR_AVOIDANCE", "0").strip().lower() in ("1", "true", "yes"):
            return PURE_AIR_SYSTEM_PROMPT
        return PURE_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class _NoOpVLM(BaseGUIAgent):
    """Placeholder backend when `grounding_mode == 'direct_coords'` (zero external VLM calls)."""

    def predict(self, prompt_image, instruction, history, batch=None, state=None, gripper_status=None):
        raise RuntimeError("_NoOpVLM does not run Planner predict(); external RL policy supplies actions.")


class WiggleLiberoEnv(StatefulEnv):
    """PEAR StatefulEnv wrapping `LiberoEnvAdapter` + `WiggleToClickAgent` (v9.8.5b) + real SAM 2.1."""

    RENDER_SIZE = 512
    WRIST_RENDER_SIZE = 256
    DEFAULT_MAX_TURNS = 16
    TRIALS_PER_TASK = 50
    VALID_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

    SINGLE_THREAD_VARIABLES = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }

    # Ray resource slot offered on rollout/single-node machines (GPUs for SAM 2.1 are assigned via WIGGLE_SAM2_GPUS
    # so 12 warm SAM 2.1 workers cleanly share GPU 3 alongside the 0.40-util Frozen Grounder on 4xH100!)
    SLOT_RESOURCE = "wiggle_libero"
    # Use 0.5 CPU per simulator actor (each subprocess pins OMP/MKL/OPENBLAS=1 and waits ~80% on vLLM/SAM2)
    # so 128-160 rollout-node servers never starve vLLM replicas or AgentLoopWorkers on 128-core nodes.
    SERVER_RESOURCES = {"num_cpus": 0.5, "resources": {SLOT_RESOURCE: 1}}
    START_TIMEOUT_S = 300.0
    OPEN_TIMEOUT_S = 180.0
    STEP_TIMEOUT_S = 1260.0
    CLOSE_TIMEOUT_S = 30.0
    REUSE_PROCESS = True

    # Protocol & conversation hooks consumed by patched `pear/envs/tool.py`
    # Exact v9.8.5b Pure System Prompt (verbatim, zero extra boilerplate)
    SCHEMA: dict[str, tuple[str, ...]] = {}
    CAMERAS = (
        "Image 1 — VIEW 1:",
        "Image 2 — VIEW 2:",
        "Image 3 — WRIST VIEW (close-up eye-in-hand camera looking directly between the fingers):",
    )
    ENVIRONMENT_PROMPT = ""
    SYSTEM_PROMPT_TEMPLATE = _WiggleSystemPromptDescriptor()
    GROUNDING_MODE = "frozen_grounder"
    LOG_KEYS = (
        "turn",
        "resolved_command",
        "epipolar_rejected",
        "reprobes",
        "grounding_time_s",
        "servo_steps",
        "servo_iterations",
        "exit_reason",
        "executor",
    )

    # Process-wide caches (stay warm across episodes when REUSE_PROCESS=True)
    _benchmark_by_suite: dict[str, Any] = {}
    _shared_sam2_predictor: Any = None
    _rendering_bound: bool = False
    _env_pool: OrderedDict[tuple[str, int, bool], tuple[Any, Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = OrderedDict()
    _ENV_POOL_MAX_SIZE: int = 1

    def __init__(self, suite: str, task_id: int, trial_id: int) -> None:
        if suite not in self.VALID_SUITES:
            raise ValueError(f"unknown suite {suite!r}; known: {self.VALID_SUITES}")
        trial_i = int(trial_id)
        if not (0 <= trial_i < self.TRIALS_PER_TASK):
            raise ValueError(f"trial {trial_i} out of range (0..{self.TRIALS_PER_TASK - 1})")

        self.suite = suite
        self.task_id = int(task_id)
        self.trial_id = trial_i

        self.max_turns = int(os.environ.get("WIGGLE_MAX_TURNS", str(self.DEFAULT_MAX_TURNS)))
        self.render_size = int(os.environ.get("WIGGLE_RENDER_SIZE", str(self.RENDER_SIZE)))
        self.wrist_render_size = int(os.environ.get("WIGGLE_WRIST_RENDER_SIZE", str(self.WRIST_RENDER_SIZE)))
        self.tracker_type = os.environ.get("WIGGLE_TRACKER_TYPE", "sam2").strip().lower()
        self.grounding_mode = os.environ.get("WIGGLE_GROUNDING_MODE", self.GROUNDING_MODE).strip().lower()
        self.enable_wildcam = os.environ.get("WIGGLE_WILDCAM", "0").strip() in ("1", "true", "True")
        self.enable_camera_kick = os.environ.get("WIGGLE_CAMERA_KICK", "0").strip() in ("1", "true", "True")
        self.pure_air_avoidance = os.environ.get("WIGGLE_PURE_AIR_AVOIDANCE", "0").strip().lower() in ("1", "true", "yes")
        if _semantic_click():
            if self.grounding_mode != "frozen_grounder" or self.enable_wildcam or self.enable_camera_kick:
                raise ValueError("semantic_click requires fixed calibrated cameras and frozen_grounder")
            if os.environ.get("WIGGLE_JOINT_GROUNDER", "0").lower() in ("1", "true", "yes"):
                raise ValueError("The V2 per-view training proxy cannot consume a two-image completion")
            self.tracker_type = "calibrated"
            self.pure_air_avoidance = True
        raw_shaped = os.environ.get("WIGGLE_SHAPED_SUCCESS_REWARD")
        self.shaped_success_reward = (
            self.pure_air_avoidance
            if raw_shaped is None or raw_shaped.strip() == ""
            else raw_shaped.strip().lower() in ("1", "true", "yes")
        )
        self._bad_collisions: int = 0

        self.raw_env: Any = None
        self._raw_env_pool_key: Optional[tuple[str, int, bool]] = None
        self._raw_env_orig_cams: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.env: Any = None  # LiberoEnvAdapter or WildCamWrapper
        self.adapter: Any = None
        self.tracker: Any = None
        self.agent: Optional[WiggleToClickAgent] = None
        self.instruction: str = ""
        self.turn_idx: int = 0
        self.history: list[str] = []
        self._last_batch: Optional[CameraBatch] = None
        self._epipolar_line_v2: Optional[tuple[tuple[int, int], tuple[int, int]]] = None
        self._last_click_v1: Optional[np.ndarray] = None

    @classmethod
    def server_n(cls, config: dict[str, Any], cluster_resources: dict[str, float]) -> int:
        if config.get("server_n") is not None:
            return int(config["server_n"])
        slot_n = int(cluster_resources.get(cls.SLOT_RESOURCE, 0))
        if slot_n == 0:
            raise RuntimeError(
                f"no machine of the Ray cluster offers the resource {cls.SLOT_RESOURCE!r}: "
                "start Ray with custom resource 'wiggle_libero' (see start_ray_4xh100.sh)"
            )
        return slot_n

    @classmethod
    def session_cap(cls, config: dict[str, Any]) -> int | None:
        if config.get("session_cap") is not None:
            return int(config["session_cap"])
        return None

    @staticmethod
    def _pick_sam2_gpu(sam2_gpus_csv: str, context: ServerContext) -> str:
        """Deterministically pick one GPU from `WIGGLE_SAM2_GPUS` (e.g. '3' on 4xH100, '4,4,4,5' for weighted split)."""
        if context.gpu_ids:
            return str(context.gpu_ids[0])
        gpus = [g.strip() for g in sam2_gpus_csv.split(",") if g.strip()]
        if not gpus:
            return "0"
        if len(gpus) == 1:
            return gpus[0]
        # Exact per-node round-robin via a node-local counter file (never fcntl.flock on shared NFS/Lustre!).
        try:
            import fcntl

            local_rr_dir = Path(
                os.environ.get("WIGGLE_SAM2_RR_DIR") or os.environ.get("LOCAL_DIR") or "/tmp"
            )
            local_rr_dir.mkdir(parents=True, exist_ok=True)
            run_tag = hashlib.sha1(str(context.log_dir.parent.resolve()).encode("utf-8")).hexdigest()[:12]
            host_tag = socket.gethostname().replace("/", "_")
            counter_path = local_rr_dir / f".wiggle_sam2_gpu_rr_{run_tag}_{host_tag}"
            with open(counter_path, "a+", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                f.seek(0)
                raw = f.read().strip()
                idx = int(raw) if raw.isdigit() else 0
                f.seek(0)
                f.truncate()
                f.write(str(idx + 1))
                f.flush()
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            return gpus[idx % len(gpus)]
        except Exception:
            digest = hashlib.sha1(str(context.log_dir.name).encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % len(gpus)
            return gpus[idx]

    @classmethod
    def setup_env(cls, context: ServerContext) -> tuple[list[SimulatorProcess], int]:
        """Configure one warm SAM 2.1 + hardware EGL LIBERO subprocess per server slot."""
        variables = {
            **os.environ,
            **cls.SINGLE_THREAD_VARIABLES,
        }
        cfg_env_map = {
            "grounder_url": "WIGGLE_GROUNDER_URL",
            "grounder_model": "WIGGLE_GROUNDER_MODEL",
            "grounder_temperature": "WIGGLE_GROUNDER_TEMPERATURE",
            "grounder_format": "WIGGLE_GROUNDER_FORMAT",
            "pure_air_avoidance": "WIGGLE_PURE_AIR_AVOIDANCE",
            "shaped_success_reward": "WIGGLE_SHAPED_SUCCESS_REWARD",
            "tracker_type": "WIGGLE_TRACKER_TYPE",
            "grounding_mode": "WIGGLE_GROUNDING_MODE",
            "max_turns": "WIGGLE_MAX_TURNS",
            "render_size": "WIGGLE_RENDER_SIZE",
            "wrist_render_size": "WIGGLE_WRIST_RENDER_SIZE",
            "wildcam": "WIGGLE_WILDCAM",
            "camera_kick": "WIGGLE_CAMERA_KICK",
            "sam2_ckpt": "SAM2_CHECKPOINT",
            "sam2_gpus": "WIGGLE_SAM2_GPUS",
        }
        for cfg_k, env_k in cfg_env_map.items():
            val = context.config.get(cfg_k)
            if val is not None and str(val) != "":
                variables[env_k] = str(val)

        if _semantic_click():
            variables.update(WIGGLE_TRACKER_TYPE="calibrated", WIGGLE_PLANNER_FORMAT_MODE="strict",
                             WIGGLE_PURE_AIR_AVOIDANCE="1")
        tracker_type = variables.get("WIGGLE_TRACKER_TYPE", "sam2").strip().lower()
        if tracker_type == "sam2":
            gpu_id = cls._pick_sam2_gpu(variables.get("WIGGLE_SAM2_GPUS", "3"), context)
            variables["CUDA_VISIBLE_DEVICES"] = gpu_id
            variables["MUJOCO_GL"] = "egl"
            variables["PYOPENGL_PLATFORM"] = "egl"
            # NVIDIA EGL enumerates physical GPUs regardless of CUDA_VISIBLE_DEVICES; match physical gpu_id
            # so EGL rendering stays on GPU 3 and never steals VRAM from Trainer GPUs 0-1.
            variables["MUJOCO_EGL_DEVICE_ID"] = variables.get("WIGGLE_EGL_DEVICE_ID") or gpu_id
            variables.setdefault("__GL_SHADER_DISK_CACHE_PATH", f"/tmp/nvidia-glcache-{os.getuid()}")
            variables.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        else:
            variables["CUDA_VISIBLE_DEVICES"] = ""
            variables.setdefault("MUJOCO_GL", variables.get("WIGGLE_MUJOCO_GL", "osmesa"))

        wiggle_root = variables.get("WIGGLE2CLICK_ROOT", "")
        extra_pp = variables.get("WIGGLE_EXTRA_PYTHONPATH", "")
        existing_pp = variables.get("PYTHONPATH", "")
        variables["PYTHONPATH"] = os.pathsep.join(filter(None, [wiggle_root, extra_pp, existing_pp]))
        # Ensure local Frozen Grounder HTTP calls (127.0.0.1 / localhost) never traverse system HTTP proxies
        no_proxy_parts = [p.strip() for p in variables.get("NO_PROXY", "").split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in no_proxy_parts:
                no_proxy_parts.append(host)
        variables["NO_PROXY"] = ",".join(no_proxy_parts)
        variables["no_proxy"] = variables["NO_PROXY"]
        variables.setdefault("PYTHONNOUSERSITE", "1")
        # Strip CUDA 13 forward-compat libs (used by PEAR's cu130 verl venv) so the LIBERO/SAM2 worker
        # cleanly uses the host CUDA 12.x / EGL driver stack without libcuda/libEGL version mismatch.
        if "LD_LIBRARY_PATH" in variables:
            kept_ld = [p for p in variables["LD_LIBRARY_PATH"].split(os.pathsep) if p and "cuda-compat" not in p]
            if kept_ld:
                variables["LD_LIBRARY_PATH"] = os.pathsep.join(kept_ld)
            else:
                variables.pop("LD_LIBRARY_PATH", None)

        python_bin = variables.get("LIBERO_PYTHON") or os.environ.get("PYTHON_EXECUTABLE") or "python3"
        process = SimulatorProcess(
            "wiggle_sim", cls, python_bin, [], variables, SimulatorProcess.PEAR_ROOT, context.log_dir
        )
        return [process], 1

    @classmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        return f"{env_args['suite']}/task_{env_args['task_id']}"

    @classmethod
    def validate_action(cls, action: Any) -> None:
        """Validate polymorphic 5-primitive GUI JSON via `parse_gui_command`; raise `InvalidAction` on error."""
        if not isinstance(action, dict):
            raise InvalidAction("action must be a JSON object with an 'action' key")
        clean_action = {k: v for k, v in action.items() if not str(k).startswith("_grounder_")}
        try:
            cmd = cls._decode_action(clean_action)
        except Exception as exc:
            raise InvalidAction(str(exc)) from None

        if cmd.action == "pinch":
            raise InvalidAction("v9.8.5b pure action space uses orthogonal 5 primitives (click/rotate/drag/gripper/done), not 'pinch'")

        mode = os.environ.get("WIGGLE_GROUNDING_MODE", cls.GROUNDING_MODE).strip().lower()
        if mode == "direct_coords":
            if cmd.action == "click" and cmd.target is not None:
                if cmd.target.strip().lower() not in ("current", "current_tcp", "here", "self"):
                    raise InvalidAction(
                        "direct_coords mode requires explicit 'view1' and 'view2' [0..1000] coords (or target='current')"
                    )
            if cmd.action == "rotate" and cmd.target is not None:
                raise InvalidAction(
                    "direct_coords mode requires 'angle_deg', 'finger_direction_v1', 'wrist_direction_v1', or 'wrist_direction_v2'"
                )
            if cmd.action == "drag" and (
                (cmd.start_target is not None and cmd.start_target.strip().lower() not in ("current", "current_tcp", "here", "self", "w"))
                or cmd.end_target is not None
            ):
                raise InvalidAction(
                    "direct_coords mode requires start_target='current' (or explicit start/end coords) and direction_v1"
                )

    @staticmethod
    def _decode_action(action: dict) -> GUICommand:
        if _semantic_click():
            from wiggle2click.semantic import adapter
            adapter(action)
            return gui_command_from_action(action, text=json.dumps(action))
        if planner_format_mode() == "strict":
            return gui_command_from_action(action, text=json.dumps(action))
        return parse_gui_command(json.dumps(action))

    @classmethod
    def format_turn_text(cls, result: EnvResult, reminder: str) -> str:
        """Render the EXACT v9.8.5b `OpenAICompatibleGUIAgent.predict()` user text block."""
        st = result.get("state") or {}
        instruction = result.get("instruction", "")
        cursor_block = str(st.get("cursor_and_gripper") or "").rstrip()
        hist_lines = st.get("history") or []
        if _semantic_click():
            from wiggle2click.semantic import planner_text
            return planner_text(instruction, cursor_block, hist_lines)
        hist_str = "\n".join(f"- {h}" for h in hist_lines) if hist_lines else "(none yet — initial observation)"
        parts = [f"Task instruction: {instruction}"]
        if cursor_block:
            parts.append(cursor_block)
        parts.append(f"Execution history:\n{hist_str}")
        parts.append(
            "Look carefully at the latest dual-view images and gripper state, then emit the single next 2D GUI JSON action."
        )
        return "\n".join(parts)

    @classmethod
    def format_observation(cls, result: EnvResult, reminder: str) -> list[dict[str, Any]] | None:
        """Render the EXACT v9.8.5b user turn content: 3 labelled images FIRST, then v9.8.5b user_text."""
        images = result.get("images")
        if images is None:
            return None
        blocks: list[dict[str, Any]] = []
        for label, image in zip(cls.CAMERAS, images):
            blocks.append({"type": "text", "text": label})
            blocks.append({"type": "image", "image": image})
        blocks.append({"type": "text", "text": cls.format_turn_text(result, reminder)})
        return blocks

    @classmethod
    def _bind_rendering_once(cls, tracker_type: str) -> None:
        if cls._rendering_bound:
            return
        if tracker_type == "sam2":
            os.environ.setdefault("MUJOCO_GL", "egl")
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
            default_egl = (
                os.environ.get("WIGGLE_EGL_DEVICE_ID")
                or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
                or "0"
            )
            os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", default_egl)
        else:
            os.environ.setdefault("MUJOCO_GL", os.environ.get("WIGGLE_MUJOCO_GL", "osmesa"))
        cls._rendering_bound = True

    @staticmethod
    @contextmanager
    def _permissive_torch_load():
        import torch  # type: ignore

        torch_load = torch.load

        @functools.wraps(torch_load)
        def _load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return torch_load(*args, **kwargs)

        torch.load = _load
        try:
            yield
        finally:
            torch.load = torch_load

    def _benchmark(self):
        bench = self._benchmark_by_suite.get(self.suite)
        if bench is None:
            from libero.libero.benchmark import get_benchmark_dict  # type: ignore

            bench = self._benchmark_by_suite[self.suite] = get_benchmark_dict()[self.suite]()
        return bench

    def _build_tracker(self):
        if self.tracker_type == "calibrated":
            from wiggle2click.calibrated import CalibratedHand
            if self.enable_wildcam or self.enable_camera_kick:
                raise ValueError("CalibratedHand requires fixed cameras")
            return CalibratedHand(self.adapter, self.render_size)
        if self.tracker_type == "sam2":
            from wiggle2click.tracker import SAM2HandMaskTracker

            ckpt = os.environ.get("SAM2_CHECKPOINT", "weights/sam2.1_hiera_large.pt")
            if not Path(ckpt).is_absolute() and not Path(ckpt).exists():
                wiggle_root = os.environ.get("WIGGLE2CLICK_ROOT", "")
                if wiggle_root and (Path(wiggle_root) / ckpt).exists():
                    ckpt = str(Path(wiggle_root) / ckpt)
            if self.__class__._shared_sam2_predictor is None:
                self.__class__._shared_sam2_predictor = SAM2HandMaskTracker.load_shared_predictor(
                    checkpoint=ckpt, device="cuda"
                )
            return SAM2HandMaskTracker(
                checkpoint=ckpt,
                device="cuda",
                predictor=self.__class__._shared_sam2_predictor,
                rigid_3pt_guard=True,
            )
        if self.tracker_type == "lk":
            from wiggle2click.tracker import LucasKanadeTracker

            return LucasKanadeTracker()
        raise ValueError(
            f"Unsupported WIGGLE_TRACKER_TYPE={self.tracker_type!r}; "
            "use zero-calibration pure-RGB trackers (sam2, lk) or calibrated fixed views."
        )

    def _build_vlm_backend(self) -> BaseGUIAgent:
        if self.grounding_mode == "direct_coords":
            return _NoOpVLM()
        base_url = os.environ.get("WIGGLE_GROUNDER_URL", "http://127.0.0.1:18100/v1")
        model = os.environ.get("WIGGLE_GROUNDER_MODEL", "qwen35-9b")
        api_key = os.environ.get("WIGGLE_GROUNDER_API_KEY", "EMPTY")
        grounder_temp = float(os.environ.get("WIGGLE_GROUNDER_TEMPERATURE", "0.0") or "0.0")
        grounder_format = os.environ.get("WIGGLE_GROUNDER_FORMAT", "hybrid").strip().lower() or "hybrid"
        joint_mode = os.environ.get("WIGGLE_JOINT_GROUNDER", "0").strip().lower() in ("1", "true", "yes")
        raw_dis_ov = os.environ.get("WIGGLE_DISABLE_EPIPOLAR_OVERLAY")
        disable_overlay = (
            joint_mode
            if raw_dis_ov is None or raw_dis_ov.strip() == ""
            else raw_dis_ov.strip().lower() in ("1", "true", "yes")
        )
        return GrounderOnlyBackend(
            model=model,
            base_url=base_url,
            api_key=api_key,
            grounding_max_tokens=512,
            temperature=grounder_temp,
            prompt_mode="pure",
            timeout=1200.0 if joint_mode else 60.0,
            max_retries=2,
            disable_epipolar_overlay=disable_overlay,
            grounder_format=grounder_format,
        )

    def _render_result_images(self, batch: CameraBatch) -> list[Image.Image]:
        assert self.agent is not None and self.agent.state is not None
        im1, im2 = render_cursor_overlay_views(
            batch,
            self.agent.state,
            epipolar_line_v2=self._epipolar_line_v2,
            last_click_v1=self._last_click_v1,
            draw_grid=False,
        )
        wrist = batch.wrist
        if wrist is None and self.adapter is not None and getattr(self.adapter, "_defer_wrist", False):
            wrist = self.adapter.render_wrist()
        if wrist is None:
            wrist = np.zeros((self.wrist_render_size, self.wrist_render_size, 3), dtype=np.uint8)
        return [
            Image.fromarray(im1),
            Image.fromarray(im2),
            Image.fromarray(np.ascontiguousarray(wrist)),
        ]

    @staticmethod
    def _resolved_cmd_summary(cmd: Optional[GUICommand]) -> Optional[dict[str, Any]]:
        """Serialize post-grounding command (including resolved view1/view2 coords for Phase B2 SFT)."""
        if cmd is None:
            return None
        return {
            k: v
            for k, v in asdict(cmd).items()
            if k not in ("raw_text", "raw_reasoning", "grounding_info") and v is not None
        }

    @staticmethod
    def _grounding_time_s(cmd: Optional[GUICommand]) -> float:
        if cmd is None or not isinstance(cmd.grounding_info, dict):
            return 0.0
        g = cmd.grounding_info
        t = float(g.get("ground_time_s", 0.0) or 0.0) + float(g.get("closeup_time_s", 0.0) or 0.0)
        for sub_k in ("start", "end", "held_object_align"):
            sub = g.get(sub_k)
            if isinstance(sub, dict):
                t += float(sub.get("ground_time_s", 0.0) or 0.0)
        return round(t, 3)

    def open(self) -> EnvResult:
        """Build LIBERO scene, run real pure-RGB self-discovery + active probing, and return initial 3-view obs."""
        self.close()
        self._bind_rendering_once(self.tracker_type)

        from libero.libero import get_libero_path  # type: ignore
        from libero.libero.envs import OffScreenRenderEnv  # type: ignore
        from wiggle2click.envs.libero_env import LiberoEnvAdapter, WildCamConfig, WildCamWrapper

        bench = self._benchmark()
        task = bench.get_task(self.task_id)
        self.instruction = str(task.language)
        with self._permissive_torch_load():
            inits = bench.get_task_init_states(self.task_id)
        init_state = inits[self.trial_id % len(inits)]

        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        skip_cam_obs = os.environ.get("WIGGLE_SKIP_UNUSED_CAM_OBS", "0").strip() in ("1", "true", "True")
        reuse_env = (
            os.environ.get("WIGGLE_REUSE_MUJOCO_ENV", "0").strip() in ("1", "true", "True")
            and not self.enable_wildcam
        )
        pool_key = (str(bddl), int(self.render_size), bool(skip_cam_obs))
        pooled = self.__class__._env_pool.pop(pool_key, None) if reuse_env else None
        if pooled is not None:
            self.raw_env, orig_cams = pooled
            self._raw_env_pool_key = pool_key
            self._raw_env_orig_cams = orig_cams
            sim = getattr(getattr(self.raw_env, "env", None), "sim", None)
            if sim is not None:
                # Zero MuJoCo MjData (qacc_warmstart, ctrl, contacts, time) so reused env matches fresh env bitwise.
                sim.reset()
                if orig_cams is not None:
                    sim.model.cam_pos[:] = orig_cams[0]
                    sim.model.cam_quat[:] = orig_cams[1]
                    sim.model.cam_fovy[:] = orig_cams[2]
        else:
            # Close any previously pooled OffScreenRenderEnv BEFORE constructing a new one so a single
            # process never holds two active MuJoCo EGL contexts simultaneously (prevents EGL context clobber).
            if reuse_env and self.__class__._env_pool:
                while self.__class__._env_pool:
                    _, (evicted_env, _) = self.__class__._env_pool.popitem(last=False)
                    try:
                        evicted_env.close()
                    except Exception:
                        pass
            env_kwargs: dict[str, Any] = {
                "bddl_file_name": str(bddl),
                "camera_heights": self.render_size,
                "camera_widths": self.render_size,
                "hard_reset": False,
            }
            if skip_cam_obs:
                env_kwargs["use_camera_obs"] = False
            self.raw_env = OffScreenRenderEnv(**env_kwargs)
            if reuse_env:
                self._raw_env_pool_key = pool_key
                sim = getattr(getattr(self.raw_env, "env", None), "sim", None)
                if sim is not None:
                    self._raw_env_orig_cams = (
                        sim.model.cam_pos.copy(),
                        sim.model.cam_quat.copy(),
                        sim.model.cam_fovy.copy(),
                    )
                else:
                    self._raw_env_orig_cams = None
            else:
                self._raw_env_pool_key = None
                self._raw_env_orig_cams = None
        self.raw_env.seed(42 + self.trial_id)

        self.adapter = LiberoEnvAdapter(
            self.raw_env,
            layout="dual_fixed",
            cam1_name="agentview",
            cam2_name="sideview",
            render_size=self.render_size,
            include_wrist=True,
            wrist_render_size=self.wrist_render_size,
        )
        if self.enable_wildcam:
            self.env = WildCamWrapper(
                self.adapter,
                WildCamConfig(
                    randomize_view_on_reset=True,
                    enable_camera_kick=self.enable_camera_kick,
                    seed=self.task_id * 1000 + self.trial_id,
                ),
            )
        else:
            self.env = self.adapter

        self.env.reset(init_state=init_state)
        for _ in range(10):
            self.adapter._inner_step(self.adapter._ee_pos(), self.adapter._rot_ref, -1.0)
        # Floor-level arena sideview height fix (pixel-identical to scripts/eval_libero_true_cua.py)
        ws_z = float(self.adapter._ee_pos()[2])
        if ws_z < 0.85:
            cid = self.adapter.sim.model.camera_name2id("sideview")
            self.adapter.sim.model.cam_pos[cid, 2] -= (1.15 - ws_z)
            self.adapter.sim.forward()

        self.tracker = self._build_tracker()
        vlm_backend = self._build_vlm_backend()
        cfg = WiggleToClickConfig(
            dof=4,
            mode="hand_keypoints",
            max_vlm_turns=self.max_turns,
            tau_epi=0.22,
            hover_meters=0.0 if self.pure_air_avoidance else 0.11,
            pure_air_avoidance=self.pure_air_avoidance,
            pinch_pad_depth_m=0.012,
            unocclude_yaw_deg=35.0,
            enable_epipolar_check=True,
            enable_self_discovery=True,
            track_wrist_handle=True,
            draw_coord_grid=False,
            early_stop_on_success=True,
            probe=ProbeConfig(delta_trans=0.025, delta_rot=np.deg2rad(12.0), method="central"),
            servo=BroydenServoConfig(
                alpha=0.55,
                max_step_trans=0.025,
                max_step_rot=np.deg2rad(12.0),
                pixel_tol=3.0,
                max_servo_steps=60,
                reprobe_residual_thresh=0.45,
                reprobe_streak_thresh=2,
                max_reprobes_per_cmd=2,
            ),
        )
        self.agent = WiggleToClickAgent(vlm=vlm_backend, tracker=self.tracker, config=cfg)
        self.agent.initialize(self.env)

        self.turn_idx = 0
        self._bad_collisions = 0
        self.history = []
        self._epipolar_line_v2 = None
        self._last_click_v1 = None
        batch = self.env.read_cameras()
        self.agent.state = self.agent.tracker.update(batch)
        self._last_batch = batch
        cursor_text = self.agent.format_cursor_and_gripper_text(self.env, batch, self.agent.state, prompt_mode="pure")

        return {
            "images": self._render_result_images(batch),
            "state": {
                "turn": 1,
                "max_turns": self.max_turns,
                "cursor_and_gripper": cursor_text,
                "history": self.history.copy(),
                "slip_alert": None,
            },
            "actions": [],
            "rewards": [],
            "done": False,
            "executed": 0,
            "outcome": None,
            "instruction": self.instruction,
            "turn": 0,
            "resolved_command": None,
            "epipolar_rejected": False,
            "reprobes": 0,
            "grounding_time_s": 0.0,
            "servo_steps": 0,
            "servo_iterations": 0,
            "exit_reason": None,
            "executor": None,
        }

    def step(self, action: dict[str, Any]) -> EnvResult:
        """Execute one parsed 2D GUI command and return updated cursor-overlaid 3-view observation."""
        assert self.agent is not None and self.env is not None

        clean_action = dict(action)
        proxy_url = clean_action.pop("_grounder_proxy_url", None)
        proxy_ep_uid = clean_action.pop("_grounder_episode_uid", None)
        if proxy_url and _semantic_click():
            raise InvalidAction("semantic_click requires the two-image Grounder endpoint")
        if proxy_url and hasattr(self.agent.vlm, "set_joint_grounder"):
            self.agent.vlm.set_joint_grounder(str(proxy_url), str(proxy_ep_uid or ""))

        cmd = self._decode_action(clean_action)
        # Reuse cached stationary frame from open() / previous step() so SAM 2.1 sees the EXACT 1-to-1
        # frame stream of v9.8.5b `run_episode()` with zero redundant stationary-frame updates!
        if self._last_batch is not None:
            batch_before = self._last_batch
        else:
            batch_before = self.env.read_cameras()
            self.agent.state = self.agent.tracker.update(batch_before)

        try:
            outcome, self._epipolar_line_v2, self._last_click_v1, ep_done, slip_alert = self.agent.step_turn(
                self.env,
                cmd,
                batch_before,
                turn_idx=self.turn_idx,
                max_turns=self.max_turns,
            )
        except ConnectionError as exc:
            # Grounder HTTP server died/unreachable -> restart episode cleanly instead of poisoning RL reward
            raise EpisodeLost(f"Grounder connection lost: {exc}") from exc

        self.turn_idx += 1
        if _semantic_click():
            from wiggle2click.semantic import history_line
            self.history.append(history_line(self.turn_idx, clean_action, outcome.message))
        elif cmd.action == "done":
            if ep_done:
                self.history.append("Agent signaled DONE.")
            else:
                self.history.append(f"Turn {self.turn_idx} [DONE]: {outcome.message}")
        else:
            act_summary = WiggleToClickAgent.format_action_summary(cmd)
            self.history.append(f"Turn {self.turn_idx} [{act_summary}]: {outcome.message}")
        if slip_alert:
            self.history.append(slip_alert)
            self._bad_collisions += 1
        if (
            cmd.action == "click"
            and bool(getattr(outcome, "contact_triggered", False))
            and self.agent._is_holding_object(self.env)
            and float(getattr(outcome, "final_pixel_error", 0.0)) > 15.0
        ):
            self._bad_collisions += 1

        success = bool(self.env.is_success())
        done = bool(ep_done or success or (self.turn_idx >= self.max_turns))
        if done and success:
            if self.shaped_success_reward:
                # Zero-hack lexicographic reward: failed trajectories ALWAYS receive 0.0;
                # successful trajectories earn [0.70, 1.0] (always > 0.5 so suite_success stays exact binary SR!)
                # rewarding fast, collision-free obstacle avoidance and unlocking GRPO signal on all-success groups.
                turn_pen = 0.15 * (float(self.turn_idx) / float(max(1, self.max_turns)))
                coll_pen = 0.05 * float(self._bad_collisions)
                reward = round(max(0.70, 1.0 - turn_pen - coll_pen), 4)
            else:
                reward = 1.0
        else:
            reward = 0.0

        diagnostics = getattr(outcome, "diagnostics", None)
        if os.getenv("WIGGLE_EXECUTOR_LOG") == "off":
            diagnostics = None
        resolved_cmd = self._resolved_cmd_summary(cmd)
        g_time_s = self._grounding_time_s(cmd)

        images = None
        cursor_text = ""
        if not done:
            batch_after = self.env.read_cameras()
            self.agent.state = self.agent.tracker.update(batch_after)
            if diagnostics:
                from wiggle2click.execution import vector
                diagnostics["display_tcp"] = vector(self.agent.state.tcp_pixels())
            self._last_batch = batch_after
            images = self._render_result_images(batch_after)
            cursor_text = self.agent.format_cursor_and_gripper_text(
                self.env, batch_after, self.agent.state, prompt_mode="pure"
            )
        else:
            self._last_batch = None

        return {
            "images": images,
            "state": {
                "turn": min(self.turn_idx + 1, self.max_turns),
                "max_turns": self.max_turns,
                "cursor_and_gripper": cursor_text,
                "history": self.history.copy(),
                "slip_alert": slip_alert,
            },
            "actions": [resolved_cmd],
            "rewards": [reward],
            "done": done,
            "executed": 1,
            "outcome": outcome.message,
            "instruction": self.instruction,
            "turn": self.turn_idx,
            "resolved_command": resolved_cmd,
            "epipolar_rejected": bool(outcome.epipolar_rejected),
            "reprobes": int(outcome.reprobe_count),
            "grounding_time_s": g_time_s,
            "servo_steps": int(outcome.steps_taken),
            "servo_iterations": int(getattr(outcome, "iterations", 0)),
            "exit_reason": getattr(outcome, "exit_reason", "unknown"),
            "executor": diagnostics,
        }

    def close(self) -> None:
        """Release MuJoCo scene & per-episode SAM 2.1 buffers while keeping shared SAM 2.1 weights hot."""
        had_state = (self.tracker is not None) or (self.adapter is not None) or (self.raw_env is not None)
        if self.tracker is not None and hasattr(self.tracker, "release_streams"):
            try:
                self.tracker.release_streams()
            except Exception:
                pass
        reuse_env = (
            os.environ.get("WIGGLE_REUSE_MUJOCO_ENV", "0").strip() in ("1", "true", "True")
            and not self.enable_wildcam
        )
        if reuse_env and self.raw_env is not None and self._raw_env_pool_key is not None:
            pool = self.__class__._env_pool
            old = pool.pop(self._raw_env_pool_key, None)
            if old is not None and old[0] is not self.raw_env:
                try:
                    old[0].close()
                except Exception:
                    pass
            pool[self._raw_env_pool_key] = (self.raw_env, self._raw_env_orig_cams)
            while len(pool) > self.__class__._ENV_POOL_MAX_SIZE:
                _, (evicted_env, _) = pool.popitem(last=False)
                try:
                    evicted_env.close()
                except Exception:
                    pass
        else:
            if self.adapter is not None:
                try:
                    self.adapter.close()
                except Exception:
                    pass
            elif self.raw_env is not None:
                try:
                    self.raw_env.close()
                except Exception:
                    pass
        self.raw_env = None
        self._raw_env_pool_key = None
        self._raw_env_orig_cams = None
        self.env = None
        self.adapter = None
        self.tracker = None
        self.agent = None
        self._last_batch = None
        self.history = []
        if not reuse_env:
            gc.collect()
            if self.tracker_type == "sam2":
                try:
                    import torch  # type: ignore

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        elif had_state:
            pass


class WiggleLiberoDirectEnv(WiggleLiberoEnv):
    """Phase B2 variant: pure explicit [0..1000] 2D coordinate RL with zero external Grounder calls."""

    SYSTEM_PROMPT_TEMPLATE = PURE_RL_DIRECT_COORDS_SYSTEM_PROMPT
    GROUNDING_MODE = "direct_coords"
