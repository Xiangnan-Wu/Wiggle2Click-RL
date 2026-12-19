"""Replay recorded PEAR jagged GRPO tensors on CPU from the credit evidence ZIP."""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from zipfile import ZipFile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def reconstruct(archive, dst):
    for path in ("pear/agent_loop/agent_loop.py", "pear/agent_loop/grounder_proxy.py",
                 "pear/trainer/trainer.py", "pear/envs/wiggle_libero/env.py"):
        target = dst / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.endswith("wiggle_libero/env.py"):
            data = (ROOT / "pear_bridge/wiggle_libero/env.py").read_bytes()
        else:
            name = "07_v1/effective_delta/" + path
            if name not in archive.namelist():
                name = "01_runtime/actual_source/" + path
            data = archive.read(name)
        target.write_bytes(data)
    patch = ROOT / "deploy/aidi/package/pear-credit-v2.patch"
    for options in (["--check"], []):
        subprocess.run(["git", "apply", "--whitespace=error", *options, str(patch)], cwd=dst, check=True)
    for path in dst.rglob("*.py"):
        compile(path.read_text(), str(path), "exec")


def load_trainer(path, queue):
    # Execute the same method as the job, with only the TQ I/O replaced.
    tree = ast.parse(path.read_text())
    fn, = [node for node in ast.walk(tree)
           if isinstance(node, ast.FunctionDef) and node.name == "_compute_advantage_fast_grpo"]
    scope = {"tq": queue, "TensorDict": lambda fields, **kwargs: fields}
    module = ast.Module(body=[fn], type_ignores=[])
    exec(compile(module, str(path), "exec"), scope)
    return scope[fn.name]


def jagged(rows, name):
    lengths = [0]
    values = []
    for row in rows:
        for value, count in row[name]:
            values.extend([value] * count)
        lengths.append(len(values))
    return torch.nested.nested_tensor_from_jagged(torch.tensor(values, dtype=torch.float32),
                                                  offsets=torch.tensor(lengths))


def replay(archive, step, dst):
    rows = []
    for role in ("planner", "grounder"):
        name = f"02_reward_advantage/raw_advantage_samples/{role}_step{step}.jsonl"
        for line in archive.open(name):
            row = json.loads(line)
            if row.get("has_actual_advantage") is True:
                rows.append(row)
    keys = [r["tq_key"] for r in rows]
    assert len(keys) == len(set(keys))
    batch = NS(keys=keys, tags=[{} for _ in rows], partition_id="train")
    fields = [dict(role=r["role"], planner_format_trainable=r.get("planner_format_trainable"),
                   planner_turn=r["turn_index"], planner_format_suite=r["suite"],
                   parse_ok=r.get("parse_valid"), epipolar_consistent=r.get("epipolar_consistent"),
                   epipolar_residual=r.get("epi_residual"), tau_epi=r.get("tau_epi")) for r in rows]
    data = dict(uid=[r["group_id"] for r in rows], extra_fields=fields,
                response_mask=jagged(rows, "response_mask_rle"), rm_scores=jagged(rows, "rm_scores_rle"))
    expected = jagged(rows, "advantages_rle").values()
    written = {}
    queue = NS(kv_batch_get=lambda **kwargs: data, kv_batch_put=lambda **kw: written.update(kw["fields"]))
    method = load_trainer(dst / "pear/trainer/trainer.py", queue)
    trainer = NS(config=NS(algorithm={}), _planner_format_penalty=0.25, _joint_grounder_enabled=True,
                 _grounder_epi_gating=True, _grounder_adv_scale=2.5, _grounder_neg_consistent_scale=0.05,
                 _grounder_epi_tau=0.22, _grounder_epi_penalty=0.65, _grounder_adv_mean_cap=0.0,
                 _grounder_parse_penalty=1.0, _emit_joint_grounder_metrics=lambda *args, **kwargs: None)

    def run(enabled):
        os.environ["WIGGLE_V2_PREFIX_SCALE"] = "0.30"
        for key in ("FORMAT", "LENGTH", "STAGE", "PAIRS"):
            os.environ["WIGGLE_V2_" + key] = str(int(enabled))
        metrics = {}
        method(trainer, batch, metrics)
        values = written["advantages"].values()
        assert torch.equal(values, written["returns"].values()) and torch.isfinite(values).all()
        return values, metrics

    old, _ = run(False)
    diff = (old - expected).abs().max().item()
    torch.testing.assert_close(old, expected, atol=1e-6, rtol=0)
    new, metrics = run(True)
    # Historical TQ snapshots lack simulator predicates and discarded Grounder candidates.
    # Compare on the identical recorded rows. Exercise those features separately in pytest.
    prefix = "training/v2/"
    assert metrics[prefix + "stage_scaled_rows"] == 0
    n = sum(r["response_token_count"] for r in rows if r["role"] == "planner")
    assert torch.equal(new[n:], old[n:])
    masses = {}
    for label, values in (("before", old[:n]), ("after", new[:n])):
        masses[label] = (values.abs().double().sum().item(), (-values).clamp_min(0).double().sum().item())
        assert abs(masses[label][1] / masses[label][0] - metrics[prefix + label + "_neg_share"]) < 1e-6
    print(f"step={step} rows={len(rows)} tokens={len(old)} max_error={diff:.3g} "
          f"sessions={metrics[prefix + 'sessions']} stronger_format={metrics[prefix + 'format_stronger']:.0f} "
          f"negative_share={metrics[prefix + 'before_neg_share']:.4%}->{metrics[prefix + 'after_neg_share']:.4%}")
    # Upper bound from the official task order. No BDDL states survive in this archive.
    sessions = defaultdict(list)
    offset = 0
    for row in rows:
        if row["role"] == "planner":
            end = offset + row["response_token_count"]
            mass = (-new[offset:end]).clamp_min(0).double().sum().item()
            sessions[row["rollout_id"]].append((row, mass))
            offset = end
    counts = Counter(episodes=len(sessions))
    for items in sessions.values():
        items.sort(key=lambda x: int(x[0]["turn_index"]))
        last = items[-1][0]
        if int(last["success"]):
            continue
        counts["failures"] += 1
        if last["suite"] != "libero_10" or int(last["task_id"]) == 5:
            continue
        counts["candidate_failures"] += 1
        counts["candidate_mass"] += sum(v for _, v in items)
        if not last["planner_format_trainable"]:
            counts["max_removed"] += 0.70 * sum(v for r, v in items[:-1] if not r["planner_format_trainable"])
    masses["stage_bound"] = counts
    return masses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_zip", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ZipFile(args.evidence_zip) as archive, tempfile.TemporaryDirectory() as temp:
        dst = Path(temp)
        reconstruct(archive, dst)
        results = [replay(archive, step, dst) for step in (20, 40, 50)]
    for label in ("before", "after"):
        total = sum(r[label][0] for r in results)
        print(f"{label} pooled_planner_negative_share={sum(r[label][1] for r in results) / total:.4%}")
    counts = sum((r["stage_bound"] for r in results), Counter())
    negative = sum(r["after"][1] for r in results)
    print(f"stage candidates={counts['candidate_failures']}/{counts['failures']} failures "
          f"mass_share={counts['candidate_mass']/negative:.4%} "
          f"upper_bound_removed_neg_share={counts['max_removed']/negative:.4%}")
