"""Unified Multi-Turn RURL Rollout Environment: Click-Space GRPO (Ours) vs. 3D-Pose GRPO (PEAR).

Strictly controls every variable except the action space:
- Same base VLM (e.g., Qwen2.5-VL-7B / Qwen3-VL-8B + LoRA)
- Same dual-view RGB observations (uncalibrated!)
- Same binary task-success outcome reward (plus optional format validity check)
- Same turn budget & GRPO group advantage computation
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Literal, Optional
import numpy as np

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.tracker import BaseMultiViewTracker
from wiggle2click.vlm import BaseGUIAgent, parse_gui_command, render_cursor_overlay


ActionSpace = Literal["click", "pose3d"]

POSE3D_SYSTEM_PROMPT = """You are a Robot-Use Reasoning Model controlling a 4-DoF robot arm directly in 3D space.
You see two RGB views side-by-side (VIEW 1 left, VIEW 2 right).
Output ONLY a JSON object specifying the next 3D Cartesian delta in meters/radians and gripper command:
{"thought": "...", "dx": 0.0, "dy": 0.0, "dz": 0.0, "dyaw": 0.0, "gripper": "open"|"close"|"keep", "done": false}
"""


@dataclass
class TurnRecord:
    """Single multi-turn interaction record stored for GRPO policy gradient updates."""

    prompt_image: np.ndarray
    prompt_text: str
    completion_text: str
    valid_format: bool
    feedback_msg: str


@dataclass
class RolloutEpisode:
    """One complete multi-turn rollout used in a GRPO group."""

    action_space: ActionSpace
    instruction: str
    turns: list[TurnRecord] = field(default_factory=list)
    success: bool = False
    reward: float = 0.0
    reprobes: int = 0
    epipolar_rejections: int = 0


def compute_grpo_advantages(rewards: Sequence[float] | np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Group Relative Policy Optimization (GRPO) standardized group advantages:
        A_i = (r_i - mean(r)) / (std(r) + eps).
    Returns zeros when all rollouts in the group have identical rewards (prevents NaN).
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return r
    std = float(np.std(r))
    if std < eps:
        return np.zeros_like(r)
    return (r - float(np.mean(r))) / (std + eps)


def parse_pose3d_command(text: str) -> dict:
    """Parse PEAR-style 3D JSON delta command from model completion."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in 3D pose completion: {text[:150]!r}")
    data = json.loads(match.group(0))
    return {
        "dx": float(data.get("dx", 0.0)),
        "dy": float(data.get("dy", 0.0)),
        "dz": float(data.get("dz", 0.0)),
        "dyaw": float(data.get("dyaw", 0.0)),
        "gripper": str(data.get("gripper", "keep")).lower(),
        "done": bool(data.get("done", False)),
    }


class _DummyVLM(BaseGUIAgent):
    def predict(self, prompt_image, instruction, history, batch=None, state=None):
        raise RuntimeError("External policy supplies completions in RURLRolloutEnv.")


class RURLRolloutEnv:
    """Step-by-step multi-turn RL environment supporting both `click` and `pose3d` action spaces."""

    def __init__(
        self,
        env,
        action_space: ActionSpace = "click",
        tracker: Optional[BaseMultiViewTracker] = None,
        agent_config: Optional[WiggleToClickConfig] = None,
        max_turns: int = 10,
        format_bonus: float = 0.05,
    ):
        self.env = env
        self.action_space = action_space
        self.max_turns = max_turns
        self.format_bonus = format_bonus
        self.agent_config = agent_config or WiggleToClickConfig(max_vlm_turns=max_turns)
        self.agent = WiggleToClickAgent(
            vlm=_DummyVLM(),
            tracker=tracker,
            config=self.agent_config,
        )
        self._history: list[str] = []
        self._epipolar_line = None
        self._last_click_v1 = None
        self._turn_idx = 0
        self._reprobes = 0
        self._epi_rejects = 0

    def reset(self, instruction: str) -> tuple[np.ndarray, str]:
        """Reset episode (runs 0.4s micro-probing automatically if action_space == 'click')."""
        self._instruction = instruction
        self._history = []
        self._epipolar_line = None
        self._last_click_v1 = None
        self._turn_idx = 0
        self._reprobes = 0
        self._epi_rejects = 0

        if self.action_space == "click":
            self.agent.initialize(self.env)
        return self._build_observation()

    def _build_observation(self) -> tuple[np.ndarray, str]:
        batch = self.env.read_cameras()
        if self.action_space == "click":
            assert self.agent.state is not None
            self.agent.state = self.agent.tracker.update(batch)
            img = render_cursor_overlay(
                batch,
                self.agent.state,
                epipolar_line_v2=self._epipolar_line,
                last_click_v1=self._last_click_v1,
            )
        else:
            # Side-by-side raw dual view (same pixels, no cursor overlay needed for 3D pose)
            sep = np.full((batch.view1.shape[0], 4, 3), 240, dtype=np.uint8)
            img = np.concatenate([batch.view1, sep, batch.view2], axis=1)

        hist_str = "\n".join(f"- {h}" for h in self._history[-6:]) if self._history else "(none)"
        prompt = f"Task: {self._instruction}\nHistory:\n{hist_str}\nEmit next JSON action:"
        return img, prompt

    def step(self, completion_text: str) -> tuple[np.ndarray, str, float, bool, dict]:
        """Execute one model completion string and return (next_img, next_prompt, reward, done, info)."""
        self._turn_idx += 1
        batch = self.env.read_cameras()
        valid = True
        signaled_done = False

        if self.action_space == "click":
            try:
                cmd = parse_gui_command(completion_text)
                if cmd.action == "done":
                    signaled_done = True
                    msg = "DONE"
                else:
                    out, self._epipolar_line, self._last_click_v1 = self.agent.execute_command(
                        self.env, cmd, batch
                    )
                    self._reprobes += out.reprobe_count
                    if out.epipolar_rejected:
                        self._epi_rejects += 1
                    msg = out.message
            except Exception as exc:
                valid = False
                msg = f"Invalid JSON format: {exc}"
        else:
            # PEAR-style 3D pose delta execution (clamped to realistic per-turn motion)
            try:
                parsed = parse_pose3d_command(completion_text)
                if parsed["done"]:
                    signaled_done = True
                    msg = "DONE"
                else:
                    delta = np.array([
                        np.clip(parsed["dx"], -0.15, 0.15),
                        np.clip(parsed["dy"], -0.15, 0.15),
                        np.clip(parsed["dz"], -0.15, 0.15),
                        np.clip(parsed["dyaw"], -np.pi / 2, np.pi / 2),
                    ], dtype=np.float64)
                    # Sub-step for smooth physics
                    n_sub = 4
                    for _ in range(n_sub):
                        fb = self.env.move_delta(delta / n_sub)
                        if fb.contact_triggered:
                            break
                    if parsed["gripper"] in ("open", "close"):
                        self.env.set_gripper(parsed["gripper"])  # type: ignore[arg-type]
                    msg = f"Moved 3D delta={np.round(delta, 3).tolist()} gripper={parsed['gripper']}."
            except Exception as exc:
                valid = False
                msg = f"Invalid 3D JSON format: {exc}"

        self._history.append(f"Turn {self._turn_idx}: {msg}")
        success = bool(self.env.is_success())
        done = signaled_done or success or (self._turn_idx >= self.max_turns)

        reward = 0.0
        if done:
            reward = 1.0 if success else 0.0
            if valid:
                reward += self.format_bonus

        next_img, next_prompt = self._build_observation()
        info = {
            "valid_format": valid,
            "success": success,
            "message": msg,
            "reprobes": self._reprobes,
            "epipolar_rejections": self._epi_rejects,
        }
        return next_img, next_prompt, reward, done, info
