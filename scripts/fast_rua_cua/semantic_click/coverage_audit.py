"""Read-only join of SFT4500 evidence, collection manifests, and local LIBERO hashes."""

import collections, csv, hashlib, io, json, pathlib, sys, zipfile

P = pathlib.Path
z = zipfile.ZipFile(sys.argv[1])
out = P(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)


def rows(name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))


def write(name, data):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(data[0]))
        w.writeheader()
        w.writerows(data)


def key(r):
    return r["suite"], int(r["task_id"]), int(r["trial_id"])


def state(r):
    return r["suite"], int(r["task_id"]), int(r["initial_state_id"])


a = rows("06_trajectory_metadata.csv")
v = rows("10_val400_matched.csv")
b = rows("05_initial_state_coverage.csv")
l = json.loads(z.read("01_dataset_provenance.json"))["libero"]
assert len(a) == 3900 and len(b) == 2000 and len(v) == 400
assert len(set(map(state, b))) == 2000 and len(set(map(state, v))) == 400
assert all(0 <= key(r)[2] < 50 for r in a)
seen = collections.Counter(key(r) for r in a if r["initial_state_id"] != "unknown")
assert all(seen[state(r)] == int(r["trajectory_count"]) for r in b)
old = collections.Counter(key(r) for r in a if r["source_dataset"] == "original_1400_retained")
teacher = collections.Counter(key(r) for r in a if r["source_dataset"] == "Teacher100")
combined = seen + old + teacher
verify = {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if len(sys.argv) > 3:
    lib = P(sys.argv[3])
    root = P(sys.argv[4])
    verify["benchmark"] = {k: digest(lib / k) == h for k, h in l["benchmark_sha256"].items()}
    verify["files_matched"] = sum(
        digest(lib / "init_files" / r["suite"] / (r["name"] + ".pruned_init")) == r["sha256"]
        for r in l["tasks"]
    )
    verify["bddl_matched"] = sum(
        digest(lib / "bddl_files" / r["suite"] / (r["name"] + ".bddl")) == r["bddl_sha256"]
        for r in l["tasks"]
    )
    for src, p in [
        ("original_1400_retained", root / "wiggle_pure_air_sft_merged_1400/planner_sft.jsonl"),
        ("Teacher100", next(root.glob("w2c_mixed*/current/planner_sft.jsonl"), None)),
    ]:
        if not p or not p.exists():
            continue
        raw = [json.loads(line) for line in p.open()]
        orig = {(r["id"], key(r), int(r["turns"])) for r in raw if r["suite"].startswith("libero")}
        verify[src] = sum(
            (r["source_episode_id"], key(r), int(r["planner_turns"])) in orig
            for r in a
            if r["source_dataset"] == src
        )
    verify["collector_hashes"] = {
        f.name: digest(f)
        for f in (root.parent / "pure_air_tools/scripts").glob("*.py")
        if f.name
        in [
            "decompose_rl_to_pure_air.py",
            "teacher_pure_air_collector.py",
            "rollout_native_pure_air.py",
            "rollout_h100_to_pure_air.py",
            "collect_libero10_seeds_sam2.py",
            "collect_hard4_seeds_sam2.py",
        ]
    }
val = set(map(state, v))
details = []
for r in b:
    k = state(r)
    hold = k in val or k[0] == "libero_goal" and k[2] >= 40
    details.append(
        dict(
            suite=k[0],
            task_id=k[1],
            initial_state_id=k[2],
            rft_count=seen[k],
            original_label_count=old[k],
            teacher_label_count=teacher[k],
            pooled_count=combined[k],
            in_val400=int(k in val),
            pilot_candidate=int(not hold and not combined[k]),
            state_hash=r["official_state_sha256_f64le"],
        )
    )
write("state_join.csv", details)
pilot = [r for r in details if r["pilot_candidate"]]
write("unmatched_train_candidates.csv", pilot)
bytask = []
for suite, task in sorted({state(x)[:2] for x in b}):
    g = [r for r in details if (r["suite"], r["task_id"]) == (suite, task)]
    q = [x for x in v if state(x)[:2] == (suite, task)]
    a0 = [x for x in a if key(x)[:2] == (suite, task)]
    bytask.append(
        dict(
            suite=suite,
            task=task,
            confirmed=sum(r["rft_count"] > 0 for r in g),
            with_old_labels=sum(r["pooled_count"] > 0 for r in g),
            candidates=sum(r["pilot_candidate"] for r in g),
            trajectories=len(a0),
            rotate_episodes=sum(int(x["rotate_count"]) > 0 for x in a0),
            matched_val=sum(combined[state(x)] > 0 for x in q),
            val_n=len(q),
            **{"step%d" % j: sum(int(x["step%d_success" % j]) for x in q) for j in [0, 20, 40]},
            instruction=q[0]["instruction"],
        )
    )
write("by_task.csv", bytask)
without_v1 = {key(x) for x in a if x["source_label"] != "wiggle_pure_air_sft_v1"}
summary = dict(
    provenance=verify,
    without_v1=len(without_v1),
    confirmed=len(seen),
    with_all_trial_labels=len(combined),
    unmatched_train_candidates=len(pilot),
)
for s in ["all", "libero_spatial", "libero_object", "libero_goal", "libero_10"]:
    q = [r for r in v if s in ["all", r["suite"]]]
    d = {}
    for name, c in [("confirmed", seen), ("all_labels", combined)]:
        for match in [True, False]:
            g = [r for r in q if (state(r) in c) == match]
            d[name + ("_hit" if match else "_miss")] = [len(g)] + [
                sum(int(x[f"step{j}_success"]) for x in g) for j in (0, 20, 40)
            ]
    d["states"] = sum(1 for k in combined if s in ["all", k[0]])
    summary[s] = d
print(json.dumps(summary, ensure_ascii=False))
(out / "summary.json").write_text(json.dumps(summary, indent=2))
