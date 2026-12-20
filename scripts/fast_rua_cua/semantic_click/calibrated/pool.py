"""Isolated LIBERO replay worker. Intermediate records never enter training directly."""

from __future__ import annotations

import copy
import fcntl
import json
import os
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.calibrated import CalibratedHand
from wiggle2click.envs.libero_env import LiberoEnvAdapter
from wiggle2click.geometry import (
    compute_epipolar_line_view2,
    epipolar_consistency_check,
)
from wiggle2click.types import CameraBatch, TrackingState
from wiggle2click.vlm import (
    PURE_AIR_SYSTEM_PROMPT,
    OpenAICompatibleGUIAgent,
    norm1000_to_pixels,
    parse_gui_command,
    pixels_to_norm1000,
    render_cursor_overlay_views,
)


class TeacherInjectedGrounderBackend(OpenAICompatibleGUIAgent):
    """Uses paired labels from the demonstrated motion. No network calls."""

    def __init__(self, aux_base_url: str = "http://127.0.0.1:18022/v1", aux_model: str = "qwen35-9b"):
        super().__init__(
            model=aux_model,
            base_url=aux_base_url,
            api_key="EMPTY",
            temperature=0.0,
            grounding_temperature=0.0,
            max_tokens=128,
            grounding_max_tokens=128,
            enable_thinking=False,
            grounding_enable_thinking=False,
            prompt_mode="pure",
            grounder_format="hybrid",
            timeout=60.0,
        )
        self.disable_epipolar_overlay = True
        self._pending_v1: Optional[list[float]] = None
        self._pending_v2: Optional[list[float]] = None
        self.last_recorded_grounding: Optional[dict[str, Any]] = None

    def set_teacher_grounding(self, g_v1: Optional[list[float]], g_v2: Optional[list[float]]) -> None:
        self._pending_v1 = list(g_v1) if g_v1 is not None else None
        self._pending_v2 = list(g_v2) if g_v2 is not None else None
        self.last_recorded_grounding = None

    def ground_target_dual_view(
        self,
        query: str,
        batch: CameraBatch,
        state: TrackingState,
        J: np.ndarray,
        tau_epi: float = 0.22,
        grounder_format_override: Optional[str] = None,
    ) -> dict[str, Any]:
        q_clean = query.replace('"', "'").strip()
        if grounder_format_override != "point_2d":
            raise ValueError("replay requires paired point labels")
        if self._pending_v1 is None or self._pending_v2 is None:
            raise ValueError(
                f"Teacher grounding required for query={query!r}. "
                "Provide grounder_v1 and grounder_v2 in /step."
            )

        g1, g2 = self._pending_v1, self._pending_v2
        self._pending_v1 = None
        self._pending_v2 = None

        from wiggle2click.semantic import validate_pair

        pt1, pt2 = validate_pair([g1, g2])
        c1_px = norm1000_to_pixels(pt1, batch.shape1)
        c2_px = norm1000_to_pixels(pt2, batch.shape2)
        resp1 = json.dumps({"point_2d": pt1})
        resp2 = json.dumps({"point_2d": pt2})

        u0_tcp = state.tcp_pixels()
        epi = epipolar_consistency_check(J, np.concatenate([c1_px, c2_px]) - u0_tcp, tau_epi=tau_epi)
        if not epi.is_consistent:
            raise ValueError(f"epipolar rejection {epi.residual}")
        epi_seg = compute_epipolar_line_view2(u0_tcp, c1_px, epi.null_vector, batch.shape2)

        c1_n = [round(float(v), 1) for v in pixels_to_norm1000(c1_px, batch.shape1)]
        c2_n = [round(float(v), 1) for v in pixels_to_norm1000(c2_px, batch.shape2)]

        self.last_recorded_grounding = {
            "query": q_clean,
            "format": "point_2d",
            "prompt": q_clean,
            "response_v1": resp1,
            "response_v2": resp2,
            "epipolar_residual": round(float(epi.residual), 4),
            "epipolar_consistent": bool(epi.is_consistent),
            "tau_epi": float(tau_epi),
            "v1_raw": batch.view1.copy(),
            "v2_raw": batch.view2.copy(),
        }

        return {
            "query": query,
            "grounder_format": "point_2d",
            "point_v1": c1_n,
            "point_v2": c2_n,
            "center_v1_px": c1_px,
            "center_v2_px": c2_px,
            "center_v1_norm1000": c1_n,
            "center_v2_norm1000": c2_n,
            "epipolar_residual": round(float(epi.residual), 4),
            "epipolar_consistent": bool(epi.is_consistent),
            "epipolar_disambiguated": False,
            "epipolar_line_v2": (
                [[int(epi_seg[0][0]), int(epi_seg[0][1])], [int(epi_seg[1][0]), int(epi_seg[1][1])]]
                if epi_seg is not None
                else None
            ),
            "ground_time_s": 0.0,
            "v1_reasoning": "",
            "v2_reasoning": "",
        }


def _format_pear_turn_text(instruction: str, cursor_block: str, history: list[str]) -> str:
    hist_str = "\n".join(f"- {h}" for h in history) if history else "(none yet — initial observation)"
    parts = [f"Task instruction: {instruction}"]
    if cursor_block.rstrip():
        parts.append(cursor_block.rstrip())
    parts.append(f"Execution history:\n{hist_str}")
    parts.append(
        "Look carefully at the latest dual-view images and gripper state, then emit the single next 2D GUI JSON action."
    )
    return "\n".join(parts)


class SingleEGLPool:
    """One fresh LIBERO episode at a time in an isolated process."""

    def __init__(self, aux_grounder_url: str, out_dir: Path):
        self.aux_grounder_url = aux_grounder_url
        self.out_dir = out_dir
        self._benches: dict[str, Any] = {}
        self._loaded_key: Optional[tuple[str, int]] = None
        self._raw_env: Any = None
        self._adapter: Optional[LiberoEnvAdapter] = None
        self._tracker: Optional[CalibratedHand] = None
        self._vlm = TeacherInjectedGrounderBackend(aux_base_url=aux_grounder_url)
        self._agent: Optional[WiggleToClickAgent] = None
        self._orig_cam_pos: Optional[np.ndarray] = None
        self._init_states: Any = None
        self._instruction: str = ""
        self.sessions: dict[str, dict[str, Any]] = {}

    def _get_bench(self, suite: str):
        if suite not in self._benches:
            from libero.libero import benchmark as lb

            self._benches[suite] = lb.get_benchmark_dict()[suite]()
        return self._benches[suite]

    def _ensure_env_loaded(self, suite: str, task_id: int) -> None:
        key = (suite, int(task_id))
        if self._loaded_key == key and self._raw_env is not None:
            return
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        if self._raw_env is not None:
            try:
                self._raw_env.close()
            except Exception:
                pass
            self._raw_env = None

        bench = self._get_bench(suite)
        task = bench.get_task(int(task_id))
        self._instruction = str(task.language)
        self._init_states = bench.get_task_init_states(int(task_id))
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self._raw_env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_names=["agentview", "sideview", "robot0_eye_in_hand"],
            camera_heights=512,
            camera_widths=512,
            render_gpu_device_id=0,
        )
        self._adapter = LiberoEnvAdapter(
            self._raw_env,
            layout="dual_fixed",
            cam1_name="agentview",
            cam2_name="sideview",
            render_size=512,
            include_wrist=True,
            wrist_render_size=256,
        )
        self._orig_cam_pos = self._adapter.sim.model.cam_pos.copy()
        self._tracker = CalibratedHand(self._adapter, render_size=512)
        cfg = WiggleToClickConfig(
            dof=4,
            mode="hand_keypoints",
            max_vlm_turns=16,
            tau_epi=0.22,
            hover_meters=0.0,
            pure_air_avoidance=True,
            pinch_pad_depth_m=0.012,
            unocclude_yaw_deg=35.0,
            enable_epipolar_check=True,
            enable_self_discovery=False,
            track_wrist_handle=True,
            draw_coord_grid=False,
            early_stop_on_success=True,
        )
        self._agent = WiggleToClickAgent(vlm=self._vlm, tracker=self._tracker, config=cfg)
        self._loaded_key = key

    def _render_obs(self, sess: dict[str, Any]) -> dict[str, Any]:
        assert self._adapter is not None and self._agent is not None and self._tracker is not None
        batch = self._adapter.read_cameras()
        self._agent.state = self._tracker.update(batch)
        v1_ov, v2_ov = render_cursor_overlay_views(
            batch,
            self._agent.state,
            epipolar_line_v2=sess["epi_line_v2"],
            last_click_v1=sess["last_click_v1"],
        )
        cursor_text = self._agent.format_cursor_and_gripper_text(
            self._adapter, batch, self._agent.state, prompt_mode="pure"
        )
        user_text = _format_pear_turn_text(sess["instruction"], cursor_text, sess["history"])
        success = bool(self._adapter.is_success())
        sess["last_batch"] = batch
        sess["last_obs"] = {
            "user_text": user_text,
            "v1_ov": v1_ov,
            "v2_ov": v2_ov,
            "wrist": batch.wrist.copy() if batch.wrist is not None else None,
        }
        return {
            "env_id": sess["env_id"],
            "suite": sess["suite"],
            "task_id": sess["task_id"],
            "trial_id": sess["trial_id"],
            "instruction": sess["instruction"],
            "turn_idx": sess["turn_idx"],
            "success": success,
            "ee_z_cm": round(float(self._adapter._ee_pos()[2]) * 100.0, 1),
            "holding": bool(self._agent._is_holding_object(self._adapter)),
            "cursor_text": cursor_text,
            "history": list(sess["history"]),
        }

    def open_session(
        self, env_id: str, suite: str, task_id: int, trial_id: int, max_turns: int = 16
    ) -> dict[str, Any]:
        self._ensure_env_loaded(suite, task_id)
        assert self._adapter is not None and self._agent is not None and self._orig_cam_pos is not None
        self._raw_env.seed(42 + int(trial_id))
        self._adapter.sim.model.cam_pos[:] = self._orig_cam_pos
        self._adapter._gripper_cmd = -1.0
        init_state = self._init_states[int(trial_id) % len(self._init_states)]
        self._adapter.reset(init_state=init_state)
        for _ in range(10):
            self._adapter._inner_step(self._adapter._ee_pos(), self._adapter._rot_ref, -1.0)
        ws_z = float(self._adapter._ee_pos()[2])
        if ws_z < 0.85:
            cid = self._adapter.sim.model.camera_name2id("sideview")
            self._adapter.sim.model.cam_pos[cid, 2] -= 1.15 - ws_z
            self._adapter.sim.forward()
        self._agent.config.max_vlm_turns = int(max_turns)
        self._agent.initialize(self._adapter)

        sess: dict[str, Any] = {
            "env_id": env_id,
            "suite": suite,
            "task_id": int(task_id),
            "trial_id": int(trial_id),
            "instruction": self._instruction,
            "max_turns": int(max_turns),
            "turn_idx": 0,
            "history": [],
            "epi_line_v2": None,
            "last_click_v1": None,
            "turn_records": [],
        }
        self.sessions = {env_id: sess}
        return self._render_obs(sess)

    def step_session(
        self,
        env_id: str,
        *,
        thought_cot: str,
        action_dict: dict[str, Any],
        grounder_v1: Optional[list[float]] = None,
        grounder_v2: Optional[list[float]] = None,
    ) -> dict[str, Any]:
        sess = self.sessions[env_id]
        self._ensure_env_loaded(sess["suite"], sess["task_id"])
        assert self._adapter is not None and self._agent is not None and self._tracker is not None

        batch_before = sess["last_batch"]
        obs_before = sess["last_obs"]
        self._agent.state = self._tracker.update(batch_before)

        cmd = parse_gui_command(json.dumps(action_dict))
        self._vlm.set_teacher_grounding(grounder_v1, grounder_v2)

        outcome, sess["epi_line_v2"], sess["last_click_v1"], ep_done, slip_alert = self._agent.step_turn(
            self._adapter, cmd, batch_before, turn_idx=sess["turn_idx"], max_turns=sess["max_turns"]
        )
        rec_g = self._vlm.last_recorded_grounding

        sess["turn_idx"] += 1
        if cmd.action == "done":
            sess["history"].append(
                "Agent signaled DONE." if ep_done else f"Turn {sess['turn_idx']} [DONE]: {outcome.message}"
            )
        else:
            act_summary = WiggleToClickAgent.format_action_summary(cmd)
            sess["history"].append(f"Turn {sess['turn_idx']} [{act_summary}]: {outcome.message}")
        if slip_alert:
            sess["history"].append(slip_alert)

        assistant_text = f"<think>\n{thought_cot.strip()}\n</think>\n```json\n{json.dumps(action_dict, ensure_ascii=False)}\n```"
        sess["turn_records"].append(
            {
                "turn_idx": sess["turn_idx"] - 1,
                "user_text": obs_before["user_text"],
                "v1_ov": obs_before["v1_ov"].copy(),
                "v2_ov": obs_before["v2_ov"].copy(),
                "wrist": obs_before["wrist"].copy() if obs_before["wrist"] is not None else None,
                "assistant_text": assistant_text,
                "action": copy.deepcopy(action_dict),
                "grounding": rec_g,
                "outcome_message": outcome.message,
                "contact_triggered": bool(outcome.contact_triggered),
                "epipolar_residual": float(outcome.epipolar_residual or 0.0),
                "slip": bool(slip_alert),
            }
        )

        obs_after = self._render_obs(sess)
        obs_after.update(
            {
                "epipolar_rejected": bool(outcome.epipolar_rejected),
                "epipolar_residual": round(float(outcome.epipolar_residual or 0.0), 4),
                "contact_triggered": bool(outcome.contact_triggered),
                "final_pixel_error": round(float(outcome.final_pixel_error), 2),
                "outcome_message": outcome.message,
                "slip_alert": slip_alert,
                "done": bool(ep_done or obs_after["success"] or sess["turn_idx"] >= sess["max_turns"]),
            }
        )
        return obs_after

    def save_session(
        self, env_id: str, out_dir: Optional[Path] = None, require_success: bool = True
    ) -> dict[str, Any]:
        sess = self.sessions[env_id]
        self._ensure_env_loaded(sess["suite"], sess["task_id"])
        self._tracker.sync_for_action()
        assert self._adapter is not None
        ok = bool(self._adapter.is_success())
        if require_success and not ok:
            raise ValueError(f"Episode {env_id} has success=False; refuse to save failed episode.")

        target_dir = out_dir or self.out_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        ep_tag = f"{sess['suite']}_t{sess['task_id']:02d}_s{sess['trial_id']:02d}_{uuid.uuid4().hex[:6]}"
        img_dir = target_dir / "images" / ep_tag
        img_dir.mkdir(parents=True, exist_ok=True)

        messages: list[dict[str, Any]] = [{"role": "system", "content": PURE_AIR_SYSTEM_PROMPT}]
        grounder_rows: list[dict[str, Any]] = []

        for tr in sess["turn_records"]:
            ti = tr["turn_idx"]
            p_v1 = img_dir / f"t{ti:02d}_v1_ov.png"
            p_v2 = img_dir / f"t{ti:02d}_v2_ov.png"
            Image.fromarray(tr["v1_ov"]).save(p_v1)
            Image.fromarray(tr["v2_ov"]).save(p_v2)
            blocks: list[dict[str, Any]] = [
                {"type": "text", "text": "Image 1 — VIEW 1:"},
                {"type": "image", "image": str(p_v1.relative_to(target_dir))},
                {"type": "text", "text": "Image 2 — VIEW 2:"},
                {"type": "image", "image": str(p_v2.relative_to(target_dir))},
            ]
            if tr["wrist"] is not None:
                p_w = img_dir / f"t{ti:02d}_wrist.png"
                Image.fromarray(tr["wrist"]).save(p_w)
                blocks.extend(
                    [
                        {
                            "type": "text",
                            "text": "Image 3 — WRIST VIEW (close-up eye-in-hand camera looking directly between the fingers):",
                        },
                        {"type": "image", "image": str(p_w.relative_to(target_dir))},
                    ]
                )
            blocks.append({"type": "text", "text": tr["user_text"]})
            messages.append({"role": "user", "content": blocks})
            messages.append({"role": "assistant", "content": tr["assistant_text"]})

            g = tr.get("grounding")
            if g is not None and g.get("epipolar_consistent", False):
                p_r1 = img_dir / f"t{ti:02d}_v1_raw.png"
                p_r2 = img_dir / f"t{ti:02d}_v2_raw.png"
                Image.fromarray(g["v1_raw"]).save(p_r1)
                Image.fromarray(g["v2_raw"]).save(p_r2)
                for view_tag, img_rel, resp_txt in (
                    ("v1", str(p_r1.relative_to(target_dir)), g["response_v1"]),
                    ("v2", str(p_r2.relative_to(target_dir)), g["response_v2"]),
                ):
                    grounder_rows.append(
                        {
                            "id": f"{ep_tag}_t{ti:02d}_{view_tag}",
                            "episode_id": ep_tag,
                            "suite": sess["suite"],
                            "task_id": sess["task_id"],
                            "trial_id": sess["trial_id"],
                            "view": view_tag,
                            "format": g["format"],
                            "query": g["query"],
                            "epipolar_residual": g["epipolar_residual"],
                            "epipolar_consistent": True,
                            "enable_thinking": False,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "image", "image": img_rel},
                                        {"type": "text", "text": g["prompt"]},
                                    ],
                                },
                                {"role": "assistant", "content": resp_txt},
                            ],
                        }
                    )

        planner_row = {
            "id": ep_tag,
            "suite": sess["suite"],
            "task_id": sess["task_id"],
            "trial_id": sess["trial_id"],
            "instruction": sess["instruction"],
            "pure_air_avoidance": True,
            "hover_meters": 0.0,
            "turns": len(sess["turn_records"]),
            "success": ok,
            "enable_thinking": True,
            "messages": messages,
        }

        lock_path = target_dir / ".save.lock"
        with open(lock_path, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                with open(target_dir / "planner_sft.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(planner_row, ensure_ascii=False) + "\n")
                with open(target_dir / "grounder_sft.jsonl", "a", encoding="utf-8") as f:
                    for gr in grounder_rows:
                        f.write(json.dumps(gr, ensure_ascii=False) + "\n")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

        return {
            "saved": True,
            "episode_id": ep_tag,
            "suite": sess["suite"],
            "task_id": sess["task_id"],
            "trial_id": sess["trial_id"],
            "planner_turns": len(sess["turn_records"]),
            "grounder_samples": len(grounder_rows),
            "out_dir": str(target_dir),
        }
