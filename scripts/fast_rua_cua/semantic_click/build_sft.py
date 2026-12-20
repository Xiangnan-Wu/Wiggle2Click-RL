"""Export one reviewed episode and audit its actual Qwen SFT labels."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

from pose3d import build_pair, read_replay, write_dataset
from replay_semantic import adapter, read, write
from reverse import count, mode, pair

from wiggle2click.planner_format import parse_planner_output
from wiggle2click.semantic import SYS, grounder_question, history_line, planner_text


def dumps(o):
    return json.dumps(o, ensure_ascii=False)


def emit(f, rows):
    f.write_text("".join(dumps(x) + "\n" for x in rows))


def first_returns(d, events):
    """Read the progress-aware annotations for this physical replay, preserving the first answer."""
    review = []
    for i, ev in enumerate(events):
        r = read(d / "drafts" / f"{i:02}.json")
        assert r["turn"] == i + 1 and r["prompt_version"] == "progress-free-v1"
        assert len(r["attempts"]) == 1 and r["attempts"][0]["finish"] == "stop"
        assert r["facts"]["primitive"] == ev["action"]["action"]
        assert r["facts"]["commanded_pixels_normalized"] == pair(ev)
        assert r["facts"]["jaw"] == ev["action"].get("state")
        review.append(("", r["phrase"], r["description"], ""))
    return review


def make(d, *, from_drafts=False):
    src = d / "data"
    dest = d / "sft"
    dest.mkdir(exist_ok=True)
    plan, events = read_replay(d)
    ident = plan["id"]
    pose, trajectory = build_pair(plan, events)
    review = first_returns(d, events) if from_drafts else read(d / "reviewed.json")
    assert len(events) == len(review) == plan["turns"]
    plan["messages"][0]["content"] = SYS
    plan["source_kind"] = "fast_rua_calibrated_semantic_click"
    for k in ("pure_air_avoidance", "hover_meters"):
        plan.pop(k, None)
    hist = []
    ground = []
    audit = []

    def image(path):
        assert (src / path).is_file()
        (dest / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src / path, dest / path)
        return dict(type="image", image=path)

    for i, (ev, rv) in enumerate(zip(events, review)):
        assert i == ev["turn"] and len(rv) == 4
        zh, q, s, explain = rv
        assert s.strip(), i + 1
        u, a = plan["messages"][2 * i + 1 : 2 * i + 3]
        usr = u["content"]
        txt = usr[-1]["text"].split("Execution history:")[0]
        for part in usr:
            if part["type"] == "image":
                image(part["image"])
        assert txt.startswith("Task instruction:") and "Current gripper state:" in txt
        usr[-1]["text"] = planner_text(plan["instruction"], txt.split("\n", 1)[1], hist)
        orig = ev["action"]
        cmd = orig
        if orig["action"] == "click":
            m = mode(ev, events[i - 1] if i else None)
            assert q and not re.search(r"[\[\]{}0-9]", q)
            cmd = dict(action="click", target=q, grounder_mode=m)
            assert (
                ev["label"].get("accepted") is not False
                and not ev["epipolar_rejected"]
                and ev["epipolar_residual"] <= 0.22
            ), (i, ev["label"])
            vv = pair(ev)
            question = grounder_question(m, q)
            gu = []
            for v in (1, 2):
                gu.extend(
                    [dict(type="text", text=f"VIEW {v}:"), image(f"images/{ident}/t{i:02}_v{v}_raw.png")]
                )
            gu.append(dict(type="text", text=question))
            ans = {f"v{v}": dict(point_2d=vv[v - 1]) for v in [1, 2]}
            ground.append(
                dict(
                    id=f"{ident}_t{i:02}_dual",
                    episode_id=ident,
                    suite=plan["suite"],
                    task_id=plan["task_id"],
                    trial_id=plan["trial_id"],
                    decision_turn=i,
                    view="dual",
                    format="point_2d",
                    grounder_mode=m,
                    query=q,
                    epipolar_residual=ev["epipolar_residual"],
                    epipolar_consistent=True,
                    enable_thinking=False,
                    messages=[dict(role="user", content=gu), dict(role="assistant", content=dumps(ans))],
                )
            )
        else:
            assert q is None
        adapter(cmd)
        a["content"] = "<think>\n" + s + "\n</think>\n```json\n" + dumps(cmd) + "\n```"
        parsed, _, _ = parse_planner_output(a["content"], thinking=True, finish_reason="stop")
        assert parsed == cmd, (parsed, cmd)
        msg = ev["message"].split(" [grounded")[0].replace("\n", " ").strip()
        hist.append(history_line(i + 1, cmd, msg))
        audit.append(
            dict(
                turn=i + 1,
                short=zh,
                description_zh=explain,
                words=count(s),
                history_count=i,
                cmd=cmd,
                feedback=msg,
                source_step=ev["teacher_step"],
                source_op=ev["source_op"],
                before=ev["before"],
                after=ev["after"],
                epi=ev["epipolar_residual"],
                points=pair(ev),
                old_kind=ev["label"].get("kind"),
            )
        )
    emit(dest / "planner_sft.jsonl", [plan])
    emit(dest / "grounder_sft.jsonl", ground)
    write_dataset(dest / "pose3d", [(dest, plan, pose, trajectory)])
    write(d / "turns.json", audit)
    print(ident, len(events), len(ground), flush=True)
    return plan, ground


def audit_loader(d, plan, ground):
    from train_multisource_sft import RankShardedMultiSourceDataset, load_robot_buckets
    from transformers import AutoProcessor

    dest = d / "sft"
    p, g = load_robot_buckets(dest)
    poses, extra = load_robot_buckets(dest / "pose3d")
    assert len(p) == plan["turns"] and len(g) == len(ground)
    assert len(poses) == len(p) and not extra
    proc = AutoProcessor.from_pretrained(os.environ["W2C_PROCESSOR"], local_files_only=True)
    samples = p + g + poses
    ds = RankShardedMultiSourceDataset(samples, 0, 1, proc, max_length=4096)
    result = []
    packed = []
    for idx, s in enumerate(samples):
        t = ds[idx]
        isplan = idx < len(p)
        ispose = idx >= len(p) + len(g)
        if ispose:
            i = idx - len(p) - len(g)
        else:
            i = idx if isplan else ground[idx - len(p)]["decision_turn"]
        bucket = "pose3d" if ispose else t["bucket"]
        n = int(t["input_ids"].numel())
        mask = t["labels"] != -100
        nans = int(mask.sum())
        images = int(t["image_grid_thw"].shape[0])
        decoded = proc.tokenizer.decode(t["labels"][mask].tolist(), skip_special_tokens=False)
        print(bucket, i + 1, images, n, nans, repr(decoded[:22]), repr(decoded[-25:]), flush=True)
        assert 0 < nans < n < 4096 and images == (3 if isplan or ispose else 2)
        assert mask[n - nans :].all() and not mask[: n - nans].any()
        assert (t["labels"][mask] == t["input_ids"][mask]).all()
        assert "<|im_end|>" in decoded
        if ispose:
            assert s["enable_thinking"] is False
            assert decoded.strip() == s["assistant_content"] + "<|im_end|>", repr(decoded)
        elif isplan:
            desc, answer = s["assistant_content"].split("<think>")[-1].split("</think>")
            actual_desc, actual_answer = decoded.split("</think>")
            assert (
                desc.strip() == actual_desc.strip()
                and answer.strip() == actual_answer.split("<|im_end|>")[0].strip()
            ), repr(decoded)
        else:
            assert s["assistant_content"] in decoded
        result.append(
            dict(
                bucket=bucket,
                turn=i + 1,
                tokens=n,
                masked=n - nans,
                supervised=nans,
                images=images,
                decoded=decoded,
            )
        )
        packed.append(
            dict(
                index=idx,
                turn=i + 1,
                bucket=bucket,
                input_ids=t["input_ids"].tolist(),
                labels=t["labels"].tolist(),
                image_grid_thw=t["image_grid_thw"].tolist(),
            )
        )
    write(
        d / "loader.json",
        dict(
            planner=len(p),
            grounder=len(g),
            pose3d=len(poses),
            processor="Qwen3.5-9B",
            max_length=4096,
            samples=result,
        ),
    )
    emit(d / "token_ids_labels.jsonl", packed)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    a, b = make(d, from_drafts="--from-drafts" in sys.argv[2:])
    audit_loader(d, a, b)
