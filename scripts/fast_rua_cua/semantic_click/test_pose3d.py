"""Pose export tests that do not require LIBERO, a GPU or the teacher."""

import json

import numpy as np
import pytest
from pose3d import backfill, build_pair, pose6
from scipy.spatial.transform import Rotation

from scripts.sft_data.schedule import load_robot_buckets


def sample():
    def state(i):
        return {
            "xyz_m": [i * 0.01, -0.3, 0.9],
            "rotmat": Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix().tolist(),
            "width_m": 0.027,
            "goals": {"private_goal": True},
            "objects": {"hidden": [0.8, 0.1, 0.9]},
        }

    msgs = [{"role": "system", "content": "CUA teacher"}]
    events = []
    for i, op in enumerate(["rotate", "close", "drag", "click", "open", "click"]):
        cmd = {"action": "gripper", "state": op} if op in ("open", "close") else {"action": op}
        events.append(
            {
                "turn": i,
                "teacher_step": 10 * i,
                "before": state(i),
                "after": state(i + 1),
                "action": cmd,
                "success": i == 5,
                "done": i == 5,
            }
        )
        images = [
            {"type": "image", "image": f"images/example/t{i:02}_{s}.png"} for s in ("v1_ov", "v2_ov", "wrist")
        ]
        msgs.append({"role": "user", "content": images + [{"type": "text", "text": "secret target"}]})
        msgs.append({"role": "assistant", "content": "<think>private reasoning</think>"})
    plan = {
        "id": "example",
        "suite": "libero_goal",
        "task_id": 0,
        "trial_id": 7,
        "initial_hash": "hash",
        "instruction": "Open drawer",
        "turns": len(events),
        "success": True,
        "messages": msgs,
    }
    return plan, events


def test_targets_history_and_jaw_commands():
    plan, events = sample()
    pose, traj = build_pair(plan, events)
    assert plan == sample()[0]
    assert pose["enable_thinking"] is False
    assert all(x not in str(pose) for x in ("<think>", "private", "hidden", "secret", "teacher_step", "CUA"))
    for i, (x, kb) in enumerate([(0.01, 0), (0.01, 1), (0.03, 1), (0.04, 1), (0.04, 0), (0.06, 0)]):
        row = traj["steps"][i]
        assert row == {"turn": i + 1, "teacher_step": 10 * i, "action": [x, -0.3, 0.9, 10, -20, 30, kb]}
        user, ans = pose["messages"][2 * i + 1 : 2 * i + 3]
        assert json.loads(ans["content"]) == {"action": row["action"]}
        assert [p["image"] for p in user["content"] if p["type"] == "image"] == [
            p["image"] for p in plan["messages"][2 * i + 1]["content"] if p["type"] == "image"
        ]
        current = pose6(events[i]["before"]) + [traj["steps"][i - 1]["action"][-1] if i else 0]
        text = user["content"][-1]["text"]
        assert json.dumps(current) in text and "0.027000" in text and "Open drawer" in text
        assert text.split("oldest first):\n")[1] == (
            "\n".join(json.dumps(s["action"]) for s in traj["steps"][:i]) or "None"
        )


@pytest.mark.parametrize(
    "error", ["early", "image", "index", "xyz", "rotation", "gap", "jaw", "retreat", "action"]
)
def test_bad_replay_cannot_be_exported(error):
    plan, events = sample()
    if error == "early":
        events[-1]["success"] = False
    elif error == "image":
        plan["messages"][1]["content"][0]["image"] = "images/example/t01_v1_ov.png"
    elif error == "index":
        events[1]["turn"] = 0
    elif error == "xyz":
        events[0]["after"]["xyz_m"][1] = float("nan")
    elif error == "rotation":
        events[0]["before"]["rotmat"] = np.diag([1, 1, -1]).tolist()
    elif error == "gap":
        events[0]["before"]["width_m"] = float("inf")
    elif error == "jaw":
        events[1]["action"]["state"] = "unknown"
    elif error == "retreat":
        events[4]["message"] = "Retracted 6 cm"
    elif error == "action":
        events[1]["action"]["action"] = "unsupported"
    with pytest.raises(ValueError):
        build_pair(plan, events)


def test_backfill_checks_proof_and_training_loader(tmp_path):
    plan, events = sample()
    src = tmp_path / "data"
    (src / "images/example").mkdir(parents=True)
    for msg in plan["messages"][1::2]:
        for item in msg["content"][:-1]:
            (src / item["image"]).write_bytes(b"image")
    (src / "planner_sft.jsonl").write_text(json.dumps(plan))
    (src / "replay.jsonl").write_text("".join(json.dumps(ev) + "\n" for ev in events))
    meta = dict(plan, episode_id=plan["id"], in_val400=False, tracker="CalibratedHand", replay_success=True)
    (src / "summary.json").write_text(json.dumps(meta))
    release = {"episode_id": plan["id"], "stable": True, "success_ticks_40": 40}
    (src / "release_check.json").write_text(json.dumps(release))
    proof = {
        "episode": plan["id"],
        "stability": release,
        "steps": [
            {"turn": e["turn"] + 1, "source_step": e["teacher_step"], "action": e["action"]} for e in events
        ],
    }
    (tmp_path / "boundaries").mkdir()
    (tmp_path / "boundaries/validation.json").write_text(json.dumps(proof))
    dest = tmp_path / "pose"
    backfill([tmp_path], dest)
    assert all(s["enable_thinking"] for s in load_robot_buckets(src)[0])
    poses, ground = load_robot_buckets(dest)
    assert not ground and len(poses) == len(events) and all(not s["enable_thinking"] for s in poses)
    for s in poses:
        for item in s["prompt_messages"][1]["content"]:
            if item["type"] == "image":
                assert (dest / item["image"]).read_bytes() == b"image"
    with pytest.raises(FileExistsError):
        backfill([tmp_path], dest)
    with pytest.raises(ValueError):
        backfill([tmp_path, tmp_path], tmp_path / "duplicate")
    assert not (tmp_path / "duplicate").exists()
    (src / "release_check.json").write_text(json.dumps(dict(release, success_ticks_40=39)))
    with pytest.raises(ValueError):
        backfill([tmp_path], tmp_path / "unstable")
    assert not (tmp_path / "unstable").exists()
    (src / "release_check.json").write_text(json.dumps(release))
    (src / "summary.json").write_text(json.dumps(dict(meta, in_val400=True)))
    with pytest.raises(ValueError):
        backfill([tmp_path], tmp_path / "heldout")
    assert not (tmp_path / "heldout").exists()


@pytest.mark.parametrize("mismatch", [False, True])
def test_paired_publish(tmp_path, mismatch):
    from pipeline import publish
    from pose3d import write_dataset

    src = tmp_path / "ready/replay/sft"
    plan, events = sample()
    (src / "images/example").mkdir(parents=True)
    for msg in plan["messages"][1::2]:
        for item in msg["content"][:-1]:
            (src / item["image"]).write_bytes(b"image")
    (src / "planner_sft.jsonl").write_text(json.dumps(plan) + "\n")
    (src / "grounder_sft.jsonl").write_text('{"episode_id":"example"}\n')
    pose, traj = build_pair(plan, events)
    write_dataset(src / "pose3d", [(src, plan, pose, traj)])
    records = [
        {"name": "ready", "episode": "example", "status": "ready", "planner": 6, "pose3d": 6},
        {"name": "failed", "status": "failed"},
        {"name": "intermediate", "status": "replayed"},
    ]
    final = tmp_path / "sft"
    if mismatch:
        traj["initial_hash"] = "another_state"
        (src / "pose3d/trajectories.jsonl").write_text(json.dumps(traj))
        with pytest.raises(ValueError):
            publish(tmp_path, records)
        assert not final.exists()
        return
    publish(tmp_path, records)
    for name in (
        "planner_sft.jsonl",
        "grounder_sft.jsonl",
        "pose3d/planner_sft.jsonl",
        "pose3d/trajectories.jsonl",
    ):
        assert (final / name).read_bytes() == (src / name).read_bytes()
    assert len(list((final / "pose3d/images").rglob("*.png"))) == 18
    assert [len(x) for x in load_robot_buckets(final / "pose3d")] == [6, 0]
