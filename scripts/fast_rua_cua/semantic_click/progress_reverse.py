"""One offline teacher return per action. No length targets, semantic filtering or re-grounding."""

import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

VERSION = "progress-free-v1"


def clean(s):
    return re.sub(r"\s+", " ", re.sub(r"_(?:\d+|main)(?=_|$)", "", s).replace("_", " ")).strip()


def held(st):
    return [clean(k) for k, v in st["contacts"].items() if {"left", "right"} <= set(v)]


def progress(ev, previous, phase):
    b = ev["before"]
    goals = b["goals"]
    log = []
    for e in previous:
        a = e["action"]
        label = e["label"]
        s = {"action": a["action"]}
        for k in (
            "state",
            "angle_deg",
            "wrist_direction_v1",
            "wrist_direction_v2",
            "direction_v1",
            "distance_cm",
        ):
            if k in a:
                s[k] = a[k]
        if label.get("kind"):
            s["role"] = label["kind"]
        if label.get("body"):
            s["reference"] = clean(label["body"])
        s["feedback"] = e["message"].split(" [grounded")[0].strip()
        log.append(s)
    last = previous[-1] if previous else None
    released = []
    if last and last["action"].get("state") == "open":
        released = [k for k in held(last["before"]) if k not in held(last["after"])]
    return dict(
        motion_phase=phase,
        gripper="holding" if held(b) else ("open" if b["width_m"] >= 0.07 else "see jaw gap and contacts"),
        held_objects=held(b),
        just_released=released,
        currently_satisfied=[clean(k) for k, v in goals.items() if v],
        remaining=[clean(k) for k, v in goals.items() if not v],
        all_goals_met=all(goals.values()) if goals else None,
        execution_history=log,
    )


def nonclick(instruction, f, p):
    task = """You are annotating ONE executed robot primitive from two snapshots of the same three cameras. Use the actual change to reconstruct this single step. Write only things a policy could know BEFORE it acts. Never describe a later result. Use the actual jaw state and the visible landmarks. No coordinates, simulator names, marker colors, units, identifiers or numbers. No hidden deliberation. Do not assume a prior step succeeded. No subsequent actions. Do not mention these photos as before or after photos.
Write TWO parts separated by a newline. First line: the single word NONE. """
    if f["primitive"] == "gripper":
        task += (
            "Describe the recorded finger opening or closing in place. The wrist stays put. "
            "Any hand movement must be a separate command and is outside this annotation."
        )
    elif f["primitive"] == "drag":
        task += "Describe the contact push or pull from the current position, fixed jaw state, visible direction and landmark. Do not add any grasp or release."
    elif "wrist_direction_v1" in f or "wrist_direction_v2" in f:
        view = 1 if "wrist_direction_v1" in f else 2
        task += f"Describe the intended wrist tilt in VIEW {view} only. State which way the wrist should point from the fixed fingertip midpoint in that view. Do not add a second tilt, translation or yaw."
    elif f["primitive"] == "done":
        task += "Describe visible completion and stopping without motion."
    else:
        task += "This is not a translation. Describe the jaw or wrist action as recorded."
    return (
        task
        + """
Second part: Describe this action in English in first person, in your own words. Include relevant visual cues, current grasp state, spatial relations, intended change and purpose. Opening or closing only changes the jaw command. No claim about what happened afterwards, no future step, no headings. Stay faithful to the recorded movement.
Task: """
        + instruction
        + "\nBefore-action task progress for the offline annotator only: "
        + json.dumps(p)
        + "\nRecord for the annotator only: "
        + json.dumps(f)
    )


def generate(d, out, i, plan, events):
    import reverse as rv
    import target_prompt as tp

    ev = events[i]
    file = out / f"{i:02}.json"
    if file.exists():
        return
    f = rv.facts(ev, events[i - 1] if i else None)
    m = f["grounder_mode"]
    instruction = plan["instruction"]
    prior = events[:i]
    views = ["v1_ov", "v2_ov", "wrist"]
    images = [
        d / "data/images" / plan["id"] / f"t{j:02}_{v}.png"
        if j < len(events)
        else d / "boundaries" / (v + ".png")
        for j in (i, i + 1)
        for v in views
    ]
    if m:
        text = plan["messages"][2 * i + 1]["content"][-1]["text"]
        # The same past actions are provided for every primitive in progress().
        pre = text[text.index("Current gripper state:") :].splitlines()[0]
        phase = tp.phase_for(f, ev, pre)
        p = progress(ev, prior, phase)
        messages, prompt, phase = tp.click_input(instruction, pre, f, ev, images, rv.txt, rv.vis, progress=p)
    else:
        phase = f["jaw"] or f["primitive"]
        p = progress(ev, prior, phase)
        prompt = nonclick(instruction, f, p)
        content = []
        for j, img in enumerate(images):
            content.extend([rv.txt(("BEFORE" if j < 3 else "AFTER") + " " + views[j % 3]), rv.vis(img)])
        messages = [dict(role="user", content=content + [rv.txt(prompt)])]
    payload = dict(
        model=rv.dual.MODEL,
        stream=False,
        messages=messages,
        temperature=0.15,
        chat_template_kwargs={"enable_thinking": False},
    )
    body = json.dumps(payload).encode()
    url = (
        "http://127.0.0.1:"
        + str(int(os.getenv("ANN_PORT", os.getenv("RUA_PORT", "29470"))))
        + "/v1/chat/completions"
    )
    req = urllib.request.Request(url, body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.load(r)
    choice = res["choices"][0]
    full = choice["message"]["content"] or ""
    raw = dict(
        id=res["id"],
        model=res["model"],
        request_sha256=hashlib.sha256(body).hexdigest(),
        text=full,
        finish=choice["finish_reason"],
        usage=res.get("usage"),
    )
    first, _, desc = full.strip().partition("\n")
    if not m and first.strip().lower() not in ("none", phase.lower(), f["primitive"].lower()):
        desc = full
    rec = dict(
        turn=i + 1,
        facts=f,
        phrase=first.strip() if m else None,
        description=desc.strip(),
        words=rv.count(desc),
        attempts=[raw],
        prompt_version=VERSION,
        phase=phase,
        prompt=prompt,
        before_progress=p,
    )
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    tmp.replace(file)
    print(d.name, i + 1, phase, rec["words"], raw["finish"], first[:120], flush=True)


if __name__ == "__main__":
    import reverse as rv

    d, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=True)
    (plan,) = rv.lines(d / "data/planner_sft.jsonl")
    events = rv.lines(d / "data/replay.jsonl")
    assert rv.read(d / "boundaries/validation.json")["episode"] == plan["id"]
    idx = [int(x) - 1 for x in sys.argv[3:]] if len(sys.argv) > 3 else range(len(events))
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: generate(d, out, i, plan, events), idx))
