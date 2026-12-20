"""Build one absolute 7D action per accepted CUA decision, without running the simulator."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

IDENTITY = ("id", "suite", "task_id", "trial_id", "initial_hash", "instruction", "turns", "success")
SYSTEM = (
    "Control the robot using the current two external views, wrist view, gripper state and action history. "
    'Return only {"action":[x,y,z,roll,pitch,yaw,kb]}. Target the absolute gripper0_grip_site pose '
    "in the world frame. Position is in meters. Roll, pitch and yaw are in degrees about fixed X, Y, Z "
    "axes, respectively (R = Rz @ Ry @ Rx). Use kb=0 for open and kb=1 for closed. "
    "To change only the gripper, keep the current pose."
)


def pose6(state):
    xyz = np.asarray(state["xyz_m"], dtype=float)
    rot = np.asarray(state["rotmat"], dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Invalid grip site position")
    if (
        rot.shape != (3, 3)
        or not np.isfinite(rot).all()
        or not np.allclose(rot.T @ rot, np.eye(3), rtol=0, atol=1e-6)
        or np.linalg.det(rot) < 0
    ):
        raise ValueError("Invalid grip site rotation")
    rpy = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
    return np.round(xyz, 6).tolist() + np.round(rpy, 4).tolist()


def image_paths(plan, i):
    eid = plan["id"]
    if Path(eid).name != eid or eid in ("", ".", ".."):
        raise ValueError("Invalid episode id")
    expected = [f"images/{eid}/t{i:02}_{suffix}.png" for suffix in ("v1_ov", "v2_ov", "wrist")]
    user, answer = plan["messages"][2 * i + 1 : 2 * i + 3]
    if user["role"] != "user" or answer["role"] != "assistant":
        raise ValueError("Invalid planner message order")
    if [p["image"] for p in user["content"] if p["type"] == "image"] != expected:
        raise ValueError(f"Misaligned images at turn {i + 1}")
    return expected


def build_pair(plan, events):
    """Only the current observation and previously issued 7D commands enter each prompt."""
    meta = {k: plan[k] for k in IDENTITY}
    if (
        not events
        or not plan["success"]
        or len(events) != plan["turns"]
        or len(plan["messages"]) != 1 + 2 * len(events)
        or not events[-1]["success"]
        or not events[-1]["done"]
    ):
        raise ValueError("Incomplete CUA trajectory")
    msgs = [{"role": "system", "content": SYSTEM}]
    steps = []
    history = []
    kb = 0  # The calibrated LIBERO executor starts open. Contact width does not determine the command.
    for i, ev in enumerate(events):
        if ev["turn"] != i:
            raise ValueError("Out-of-order CUA events")
        before = pose6(ev["before"])
        width = float(ev["before"]["width_m"])
        if not np.isfinite(width):
            raise ValueError("Invalid gripper width")
        content = []
        for view, path in zip(("VIEW 1", "VIEW 2", "WRIST VIEW"), image_paths(plan, i)):
            content.extend([{"type": "text", "text": view + ":"}, {"type": "image", "image": path}])
        text = (
            f"Task instruction: {plan['instruction']}\n"
            f"Current pose and last commanded kb: {json.dumps(before + [kb])}\n"
            f"Measured gripper opening (m): {width:.6f}\n"
            "Previous actions (oldest first):\n" + ("\n".join(history) or "None")
        )
        content.append({"type": "text", "text": text})
        msgs.append({"role": "user", "content": content})

        cmd = ev["action"]
        if cmd["action"] == "gripper":
            if cmd["state"] not in ("open", "close") or "Retracted 6 cm" in (ev.get("message") or ""):
                raise ValueError("Invalid or legacy gripper action")
            kb = int(cmd["state"] == "close")
            target = before  # Ignore passive drift caused by finger contact.
        elif cmd["action"] in ("click", "rotate", "drag"):
            target = pose6(ev["after"])
        else:
            raise ValueError(f"Unsupported motion at turn {i + 1}")
        action = target + [kb]
        steps.append({"turn": i + 1, "teacher_step": ev["teacher_step"], "action": action})
        msgs.append({"role": "assistant", "content": json.dumps({"action": action})})
        history.append(json.dumps(action))
    pose = dict(**meta, source_kind="fast_rua_calibrated_pose3d", enable_thinking=False, messages=msgs)
    trajectory = dict(
        **meta,
        frame="world",
        site="gripper0_grip_site",
        position_unit="m",
        rotation="extrinsic_xyz_deg",
        kb={"open": 0, "close": 1},
        steps=steps,
    )
    return pose, trajectory


def read_replay(work):
    """Require the same calibrated success and post-release proof for online and offline export."""
    data = work / "data"
    plan = json.loads((data / "planner_sft.jsonl").read_text())
    meta = json.loads((data / "summary.json").read_text())
    release = json.loads((data / "release_check.json").read_text())
    proof = json.loads((work / "boundaries/validation.json").read_text())
    if (
        meta["in_val400"] is not False
        or not meta["replay_success"]
        or meta["tracker"] != "CalibratedHand"
        or not plan["initial_hash"]
        or meta["initial_hash"] != plan["initial_hash"]
        or not (plan["id"] == meta["episode_id"] == proof["episode"] == release["episode_id"])
        or any(meta[k] != plan[k] for k in ("suite", "task_id", "trial_id", "turns"))
        or (plan["suite"] == "libero_goal" and plan["trial_id"] >= 40)
        or any(not x["stable"] or x["success_ticks_40"] != 40 for x in (release, proof["stability"]))
    ):
        raise ValueError(f"Unverified or held-out replay: {work}")
    events = [json.loads(line) for line in (data / "replay.jsonl").read_text().splitlines()]
    if [(e["turn"] + 1, e["teacher_step"], e["action"]) for e in events] != [
        (s["turn"], s["source_step"], s["action"]) for s in proof["steps"]
    ]:
        raise ValueError("Replay and validation steps do not match")
    return plan, events


def write_dataset(out, pairs):
    """Write a standalone training root. Link the three current images to the matching CUA files."""
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    with (out / "planner_sft.jsonl").open("w") as plans, (out / "trajectories.jsonl").open("w") as trajs:
        for src, cua, pose, traj in pairs:
            n = cua["turns"]
            if (
                cua["id"] in seen
                or not n
                or any(cua[k] != pose[k] or cua[k] != traj[k] for k in IDENTITY)
                or pose["enable_thinking"] is not False
                or len(traj["steps"]) != n
                or len(pose["messages"]) != 2 * n + 1
                or len(cua["messages"]) != 2 * n + 1
            ):
                raise ValueError("Mismatched or duplicate CUA/Pose episode")
            seen.add(cua["id"])
            for i, step in enumerate(traj["steps"]):
                paths = image_paths(cua, i)
                if (
                    paths != image_paths(pose, i)
                    or step["turn"] != i + 1
                    or json.loads(pose["messages"][2 * i + 2]["content"]) != {"action": step["action"]}
                ):
                    raise ValueError("Mismatched CUA/Pose turn")
                for path in paths:
                    dest = out / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists():
                        if dest.samefile(src / path):
                            continue
                        dest.unlink()
                    try:
                        os.link(src / path, dest)
                    except OSError:  # Cross-device export or a filesystem without hard links.
                        shutil.copyfile(src / path, dest)
            plans.write(json.dumps(pose, ensure_ascii=False, allow_nan=False) + "\n")
            trajs.write(json.dumps(traj, ensure_ascii=False, allow_nan=False) + "\n")


def backfill(replays, output):
    def pairs():
        for work in replays:
            plan, events = read_replay(work)
            yield work / "data", plan, *build_pair(plan, events)

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "pose3d"
        write_dataset(stage, pairs())
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="append", type=Path, required=True, help="Verified CUA replay directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="New Pose-only dataset directory")
    args = parser.parse_args()
    backfill(args.replay, args.output)
