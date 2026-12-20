"""Compile captured tool motion into W2C commands, execute in a fresh scene and gate export."""

import csv
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
from pool import SingleEGLPool
from scipy.spatial.transform import Rotation

from wiggle2click.calibrated import CalibratedHand


class Pool(SingleEGLPool):
    def _render_obs(self, sess):
        old = self._adapter._defer_wrist
        try:
            self._adapter._defer_wrist = False
            r = super()._render_obs(sess)
            assert sess["last_batch"].wrist is not None
            return r
        finally:
            self._adapter._defer_wrist = old


def pose(p):
    M = np.array(p["site"])
    return M[:3, 3], M[:3, :3]


def segments(rows):
    prev = rows[0]
    for _, seq in itertools.groupby(rows[1:], lambda r: r["seq"]):
        block = list(seq)
        from motion import waypoints

        yield from waypoints(prev, block)
        prev = block[-1]


def pos_target(a):
    return np.array(a["site"])[:3, 3]


def site(adapter):
    sim = adapter.sim
    i = sim.model.site_name2id("gripper0_grip_site")
    return np.array(sim.data.site_xpos[i]).copy(), np.array(sim.data.site_xmat[i]).reshape(3, 3).copy()


def angles(m):
    return Rotation.from_matrix(m).as_euler("xyz", degrees=True).round(3).tolist()


def main():
    src = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    check = "--test" in sys.argv
    dest.mkdir(parents=True, exist_ok=False)
    res = json.loads(next(src.glob("libero*/result.json")).read_text())
    data = [json.loads(s) for s in (src / "motion.jsonl").read_text().splitlines()]
    task = res["task_index"]
    suite = res["suite"]
    trial = res["init_state"]
    assert len(data) == res["step"] + 1 and all(k == x["step"] for k, x in enumerate(data))
    assert data[0]["task"] == res["task"] and trial == res["seed"] % 50
    expected = next(
        r["state_hash"]
        for r in csv.DictReader(open("audit/state_join.csv", encoding="utf-8-sig"))
        if (r["suite"], int(r["task_id"]), int(r["initial_state_id"])) == (suite, task, trial)
    )
    assert expected == data[0]["initial_hash"]
    if not check:
        assert not src.name.startswith("scripted")
        assert json.loads((src / "teacher.json").read_text())["model"] == "Fast-RUA-27B-RL"
        assert res["success"] and data[-1]["success"], "teacher did not complete task"
    pool = Pool("http://127.0.0.1:1/v1", dest)
    obs = pool.open_session("cua", suite, task, trial, max_turns=24)
    assert isinstance(pool._tracker, CalibratedHand)
    a = pool._adapter
    assert hashlib.sha256(np.asarray(pool._init_states[trial], dtype="<f8").tobytes()).hexdigest() == expected
    assert pool._instruction.strip() == res["instruction"].strip()
    assert not obs["success"]

    def snap():
        p, R = site(a)
        return dict(xyz_m=p.tolist(), rotmat=R.tolist(), rpy_deg=angles(R), width_m=a.gripper_opening_m())

    replay = []

    def apply(row, cmd, caption, labels=(None, None)):
        nonlocal obs
        if obs.get("done"):
            return
        bef = snap()
        obs = pool.step_session(
            "cua", thought_cot=caption, action_dict=cmd, grounder_v1=labels[0], grounder_v2=labels[1]
        )
        event = dict(
            teacher_step=row["step"],
            seq=row["seq"],
            source_op=row["op"],
            action=cmd,
            targets=labels,
            before=bef,
            after=snap(),
            success=bool(obs.get("success")),
            message=obs.get("message"),
            epipolar_rejected=bool(obs.get("epipolar_rejected")),
        )
        replay.append(event)
        with (dest / "replay.jsonl").open("a") as f:
            f.write(json.dumps(event, default=float) + "\n")
        print(
            len(replay),
            cmd,
            np.round(site(a)[0], 4),
            "expected",
            pos_target(row).round(4),
            "success",
            obs.get("success"),
            "epipolar_rejected",
            event["epipolar_rejected"],
            flush=True,
        )
        if event["epipolar_rejected"]:
            raise ValueError("rejected waypoint")
        if not check and len(replay) > 24:
            raise ValueError("exceeded turn budget")

    grip = "open"
    parts = list(segments(data))
    prealign = os.getenv("PREALIGN", "0") == "1"
    if prealign:
        # If a descent stalled before a second, tilted descent, approach at the
        # teacher's final angle from clearance, omitting the intermediate contact.
        compressed = []
        for idx, (prev, row, change) in enumerate(parts):
            if compressed:
                prev = compressed[-1][1]
            if (
                idx + 2 < len(parts)
                and row["op"] == "goto"
                and parts[idx + 1][1]["op"] == "goto"
                and parts[idx + 2][1]["op"] == "gripper"
                and parts[idx + 2][2] == "close"
            ):
                p0 = pos_target(prev)
                p1, m1 = pose(row)
                p2, m2 = pose(parts[idx + 1][1])
                if (
                    p0[2] > p1[2] + 0.03
                    and p1[2] > p2[2] + 0.005
                    and np.linalg.norm(p2[:2] - p1[:2]) < 0.015
                    and m1[:, 2] @ m2[:, 2] < np.cos(np.deg2rad(6))
                ):
                    continue
            compressed.append((prev, row, change))
        parts = compressed
    from primitive_actions import compile_actions

    compile_actions(
        pool,
        parts,
        site,
        apply,
        lambda: obs.get("done"),
        tilt_deg=float(os.getenv("TILT_DEG", 12)),
        shift_mm=float(os.getenv("SHIFT_MM", 0)),
    )
    passed = bool(obs.get("success") and a.is_success() and len(replay) <= 24 and not check)
    info = dict(
        teacher=res["success"],
        suite=suite,
        task_id=task,
        initial_state_id=trial,
        initial_hash=expected,
        replay_success=passed,
        tracker="CalibratedHand",
        turns=len(replay),
        check_only=check,
        prealign=prealign,
        compiler="semantic_five",
        teacher_steps=res["step"],
        teacher_turns=res["turns"],
        source=str(src),
        source_hash=hashlib.sha256((src / "motion.jsonl").read_bytes()).hexdigest(),
        tilt_threshold_deg=float(os.getenv("TILT_DEG", 12)),
        direct_only=bool(os.getenv("DIRECT_ONLY")),
        label_style="short action descriptions",
        shift_mm=float(os.getenv("SHIFT_MM", 0)),
    )
    if passed:
        info.update(pool.save_session("cua", require_success=True))
        assert info["saved"] and info["planner_turns"] == len(replay)
    (dest / "summary.json").write_text(json.dumps(info, indent=2))
    print(info)
    pool._raw_env.close()


if __name__ == "__main__":
    main()
