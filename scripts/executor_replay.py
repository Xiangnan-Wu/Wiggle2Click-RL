"""Fixed first-click LIBERO probes. No Planner/Grounder server or policy weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np

from wiggle_libero.env import WiggleLiberoEnv
from wiggle2click import agent
from wiggle2click.envs.libero_env import LiberoEnvAdapter
from wiggle2click.tracker import SAM2HandMaskTracker
from wiggle2click.vlm import OpenAICompatibleGUIAgent


def digest(*a):
    return hashlib.sha256(b"".join(np.asarray(x).tobytes() for x in a)).hexdigest()


def pose(adapter):
    return np.r_[adapter._ee_pos() * 1000, adapter._ee_rotmat().ravel()].tolist()


class FixedGrounder:
    grounder_format = "hybrid"
    disable_epipolar_overlay = True

    def __init__(self, points, result):
        self.points, self.result = points, result

    def _call_json_single_image_tagged(self, img, query, unused, tags):
        return {"point_2d": self.points[int(tags["X-Wiggle-View"] == "v2")]}, "", 0.

    def _report_epipolar_feedback(self, *args):
        pass

    def ground_target_dual_view(self, query, batch, state, J, **kw):
        self.result.update(J_after=J.tolist(), vis_after=state.tcp_visibility().tolist(),
                           tcp_after=state.tcp_pixels().tolist(), anchor=list(state.tcp_anchor_modes()))
        return OpenAICompatibleGUIAgent.ground_target_dual_view(self, query, batch, state, J, **kw)


class Frames:
    def __init__(self, env=None, frames=()):
        self.env, self.frames = env, list(frames)

    def set_gripper(self, action):
        if self.env is not None:
            return self.env.set_gripper(action)

    def read_cameras(self):
        if self.env is None:
            return self.frames.pop(0)
        frame = self.env.read_cameras()
        self.frames.append(frame)
        return frame


def repeat_images(frames, args, kwargs, reanchor):
    # RNG perturbations are confined to offline test threads, never training.
    def replay(seed):
        cv2.setRNGSeed(seed)
        if seed >= 40:
            cv2.setRNGSeed(seed - 40)
            cv2.randu(np.empty((seed - 37, 2), dtype=np.float32), 0, 1)
        k1, k2, *_ = reanchor(Frames(frames=frames), *args, **kwargs)
        return dict(hash=digest(k1, k2), points=np.vstack([k1, k2]).tolist(),
                    thread=__import__("threading").get_ident(), seed=seed % 40, perturbed=seed >= 40)
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(replay, range(80)))


def run(case, seed, history, repeat, frames_dir):
    result = dict(case=case, seed=seed, history=history, pid=os.getpid())
    env = WiggleLiberoEnv(case["suite"], case["task_id"], case["trial_id"])
    inner, initialize = LiberoEnvAdapter._inner_step, SAM2HandMaskTracker.initialize
    reanchor = agent.reanchor_open_fingertips_in_place
    sampler = FixedGrounder(case["points"], result)
    env._build_vlm_backend = lambda: sampler

    def settle(adapter, *a, **kw):
        if "before" in result:
            return inner(adapter, *a, **kw)
        sim = adapter.sim.data
        grip = adapter.env.env.robots[0].gripper
        result.update(before=digest(sim.qpos, sim.qvel), action=grip.current_action.tolist())
        r = inner(adapter, *a, **kw)
        result.update(ctrl=sim.ctrl.tolist(), after=digest(sim.qpos, sim.qvel))
        return r

    def init(tracker, batch, k1, k2, **kw):
        result.setdefault("sam2", []).append(np.vstack([k1, k2]).tolist())
        return initialize(tracker, batch, k1, k2, **kw)

    def capture(robot, *a, **kw):
        recorder = Frames(robot)
        args = reanchor(recorder, *a, **kw)
        result.update(tips=np.vstack(args[:2]).tolist(),
                      images=[digest(x.view1, x.view2) for x in recorder.frames])
        if repeat:
            result["image_tests"] = repeat_images(recorder.frames, a, kw, reanchor)
        if frames_dir:
            frames_dir.mkdir(parents=True, exist_ok=True)
            for j, b in enumerate(recorder.frames):
                for v, img in enumerate((b.view1, b.view2)):
                    cv2.imwrite(str(frames_dir / f"{j}-{v}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return args

    real_reset = LiberoEnvAdapter.reset

    def reset(adapter, *a, **kw):
        result["prior"] = adapter.env.env.robots[0].gripper.current_action.tolist()
        batch = real_reset(adapter, *a, **kw)
        sim = adapter.sim.data
        result.update(settled_pose=pose(adapter), settled_views=[digest(batch.view1), digest(batch.view2)],
                      qpos=sim.qpos.tolist(), qvel=sim.qvel.tolist())
        return batch

    cv2.setRNGSeed(0)
    start = time.perf_counter()
    try:
        with patch.object(LiberoEnvAdapter, "_inner_step", settle), \
                patch.object(LiberoEnvAdapter, "reset", reset), \
                patch.object(SAM2HandMaskTracker, "initialize", init), \
                patch.object(agent, "reanchor_open_fingertips_in_place", capture):
            first = env.open()
            a = env.agent
            result.update(open_s=time.perf_counter()-start, J=a.J.tolist(),
                          initial=first["state"]["cursor_and_gripper"],
                          initial_pose=pose(env.adapter), initial_tcp=a.state.tcp_pixels().tolist(),
                          initial_vis=a.state.tcp_visibility().tolist())
            move = env.adapter.move_delta
            commands = []

            def md(dx):
                if "J_after" in result:
                    commands.append(dx.tolist())
                return move(dx)

            env.adapter.move_delta = md
            cv2.setRNGSeed(seed)
            start = time.perf_counter()
            out = env.step(case["action"])
            tcp = a.state.tcp_pixels()
            target = np.ravel(case["points"]) * (env.render_size - 1) / 1000
            result.update(click_s=time.perf_counter()-start, first_cmd=commands[:1],
                          final_pose=pose(env.adapter), feedback=out["outcome"],
                          final_tcp=tcp.tolist(), final_vis=a.state.tcp_visibility().tolist(),
                          display_errors=np.linalg.norm((tcp-target).reshape(2, 2), axis=1).tolist(),
                          diagnostics=out.get("executor"), moves=out["servo_steps"])
            if "Execution/grounding error" in out["outcome"]:
                raise RuntimeError(out["outcome"])
            if history:
                env.env.set_gripper(history)
    finally:
        env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, default=0)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--repeat-images", action="store_true")
    parser.add_argument("--frames-dir", type=Path)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cases = json.loads((Path(__file__).parents[1] / "tests/executor_cases.json").read_text())
    plan = [(i, int(s), None) for i in (range(len(cases)) if args.case < 0 else [args.case])
            for s in args.seeds.split(",")]
    if args.history:
        plan = [(args.case, 0, cmd) for cmd in ("open", "close", None)]
    with open(args.output, "x") as f:
        for idx, (i, seed, end) in enumerate(plan):
            row = run(cases[i], seed, end, args.repeat_images and not idx,
                      args.frames_dir / str(idx) if args.frames_dir else None)
            row["previous"] = plan[idx-1][2] if idx else "fresh"
            row["flags"] = {k: os.environ.get(k) for k in (
                "WIGGLE_FIX_GRIPPER_RESET", "WIGGLE_DETERMINISTIC_REANCHOR",
                "WIGGLE_VALIDATE_JACOBIAN", "WIGGLE_VERIFY_CONVERGENCE", "WIGGLE_EXECUTOR_LOG")}
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print("RESULT", i, seed, row["feedback"][:80], row["display_errors"], flush=True)


if __name__ == "__main__":
    main()
