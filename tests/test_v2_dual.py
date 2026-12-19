"""CPU checks of both scheduling layouts, the AIDI entrypoints and Val400 diagnostics."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from wiggle2click import libero_validation as val
from wiggle2click.rollout_placement import device_map

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "deploy/aidi/package"


def _nodes(train):
    return [dict(NodeID=name, Alive=True, Resources={"GPU": 8, "trainer": t, "rollout": 8 - t,
                                                   "wiggle_libero": (8 - t) * 16})
            for name, t in (("head", train), ("worker", 0))]


def test_noncontiguous_devices():
    other = [("worker", [str(i)]) for i in range(8)]
    placements = [("head", [g]) for g in (7, 3, 4, 1)] + other
    assert device_map(_nodes(4), placements, 4, 16) == {"head": "1,3,4,7", "worker": "0,1,2,3,4,5,6,7"}
    assert device_map(_nodes(8), other, 8, 16) == {"worker": "0,1,2,3,4,5,6,7"}
    for bad in (placements[1:], placements + [placements[-1]], placements + [("bad", [1])]):
        with pytest.raises(RuntimeError):
            device_map(_nodes(4), bad, 4, 16)
    with pytest.raises(RuntimeError):
        device_map(_nodes(4), placements, 4, 12)


def _package(tmp):
    for name in ("v2-common.sh", "fresh-e4-2x8.sh", "resume20.sh", "run-replay.sh", "guard-rl.py"):
        shutil.copyfile(PACKAGE / name, tmp / name)
    (tmp / "Wiggle2Click-RL").symlink_to(ROOT, target_is_directory=True)
    model = tmp / "epoch_4.0"
    model.mkdir()
    (model / "SFT_DONE.txt").write_text("step=9116 epoch=4.0 tag=epoch_4.0\n")
    return dict(PATH=os.environ["PATH"], HOME=str(tmp), WORKING_PATH=str(tmp), AIDI_RL_INIT_MODEL=str(model),
                WIGGLE_REPLAY_DATA_ROOT=str(tmp), MASTER_ADDR="head", WORLD_SIZE="2",
                WIGGLE_V2_RUN_ROOT=str(tmp / "output"), RESUME_FROM="/stale/global_step_20")


@pytest.mark.parametrize("split,train,roll", [(None, 4, 12), ("8+8", 8, 8)])
def test_aidi_roles_and_real_ray_arguments(tmp_path, split, train, roll):
    """Stub the cluster runtime only. Exercise both shell branches through Ray CLI and training arguments."""
    env = _package(tmp_path)
    if split:
        env["WIGGLE_V2_SPLIT"] = split
    work = tmp_path / "runtime"
    binaries = work / "envs/verl/bin"
    binaries.mkdir(parents=True)
    pear = tmp_path / "pear"
    (pear / "pear/trainer").mkdir(parents=True)
    for name in ("engine", "trainer"):
        (pear / f"pear/trainer/{name}.py").write_text("planner_replay_plan wiggle2click.libero_validation")
    (pear / "3rdparty/verl/patches").mkdir(parents=True)
    (pear / "3rdparty/verl/patches/0054-preserve-planner-finish-reason.patch").touch()
    (pear / "3rdparty/verl/scripts").mkdir()
    (pear / "3rdparty/verl/scripts/checkout_verl.sh").touch()
    (tmp_path / "planner_sft.jsonl").touch()
    env.update(WORK_DIR=str(work), PEAR_ROOT=str(pear), LOCAL_DIR=str(tmp_path / "local"),
               RESULT=str(tmp_path), INSTALL_BRIDGE="0", RESTART_RAY="0", PYTHON=sys.executable)
    env["PATH"] = f"{binaries}:{env['PATH']}"

    def script(path, text):
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + text + "\n")
        path.chmod(0o755)

    script(binaries / "git", 'exit 0')
    script(binaries / "readlink", 'echo "$2"')
    script(binaries / "ray", '''if [[ "$1" == start ]]; then
  printf '%s\\n' "$@" > "$RESULT/ray.$NODE_RANK"
fi''')
    script(binaries / "python", '''case "$1" in
  -) cat >/dev/null ;; # skip socket and cluster polling
  -m) if [[ "$2" == pear.trainer.main ]]; then printf '%s\\n' "$@" > "$RESULT/driver.$NODE_RANK"; fi ;;
  *) exec "$PYTHON" "$@" ;;
esac''')
    script(tmp_path / "run.sh", '''[[ -z "${RESUME_FROM:-}" && "$WIGGLE_ROUND2_RESUME" == 1 ]]
export MODEL=$AIDI_RL_INIT_MODEL RUN=$RL_RUN_DIR WIGGLE2CLICK_ROOT=$WORKING_PATH/Wiggle2Click-RL
export WIGGLE_PLANNER_FORMAT_MODE=strict
exec bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_2x8xb300.sh" "$@"''')
    for rank in ("0", "1"):
        subprocess.run(["bash", str(tmp_path / "fresh-e4-2x8.sh")], check=True,
                       env=dict(env, RANK=rank), timeout=15)
        args = (tmp_path / f"ray.{rank}").read_text().splitlines()
        assert ("--head" in args) == (rank == "0")
        assert ("--address=head:6379" in args) == (rank == "1")
        roles = json.loads(next(a.split("=", 1)[1] for a in args if a.startswith("--resources=")))
        local_train = train if rank == "0" else 0
        assert roles.get("trainer", 0) == local_train
        assert roles.get("rollout", 0) == 8 - local_train
        assert roles.get("wiggle_libero", 0) == 16 * (8 - local_train)
    assert not (tmp_path / "driver.1").exists()
    opts = dict(line.split("=", 1) for line in (tmp_path / "driver.0").read_text().splitlines() if "=" in line)
    assert opts["trainer.resume_mode"] == "disable" and "trainer.resume_from_path" not in opts
    assert opts["actor_rollout_ref.model.path"] == env["AIDI_RL_INIT_MODEL"]
    assert int(opts["trainer.n_gpus_per_node"]) == train == int(opts["actor_rollout_ref.actor.fsdp_config.fsdp_size"])
    n = "actor_rollout_ref.rollout."
    assert int(opts[n + "nnodes"]) * int(opts[n + "n_gpus_per_node"]) == roll
    assert opts[n + "tensor_model_parallel_size"] == "1" and opts["actor_rollout_ref.hybrid_engine"] == "False"
    assert opts["data.train_batch_size"] == "32" and opts[n + "n"] == "8"
    assert opts["trainer.val_before_train"] == "True" and opts["trainer.test_freq"] == "20"
    assert opts["data.val_batch_size"] == "400" and opts["run_sizes.sessions_per_replica"] == "16"
    keys = "+ray_kwargs.ray_init.runtime_env.env_vars.WIGGLE_"
    for k in ["FIX_GRIPPER_RESET", "V2_FORMAT", "V2_LENGTH", "V2_PAIRS", "V2_STAGE", "REPLAY_ENABLE"]:
        assert opts[keys + k] == "'1'"
    assert opts[keys + "PLANNER_FORMAT_MODE"] == "'strict'"


@pytest.mark.parametrize("bad", [{"RANK": "2"}, {"WORLD_SIZE": "16"}, {"WIGGLE_V2_SPLIT": "7+9"},
                                 {"WIGGLE_SESSION_CAP": "128"}, {"MASTER_ADDR": ""}])
def test_bad_layout(tmp_path, bad):
    env = dict(_package(tmp_path), RANK="0")
    env.update(bad)
    script = tmp_path / "fresh-e4-2x8.sh"
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert result.returncode and "V2_FRESH_E4" not in result.stdout


def test_val400_terminal_reasons(tmp_path, monkeypatch):
    states = [{"suite": s, "task_id": t, "trial_id": x} for s, t, x in sorted(val.expected())]
    fields = {}
    calls = []

    def run(data):
        calls.append(len(data["uid"]))
        for i, uid in enumerate(data["uid"]):
            f = dict(episode=dict(env=states[i], uid=str(uid), success=i >= 3, num_chunks=6),
                     end_reason=("parse", "budget", "env")[min(2, i)], planner_finish_reason="stop",
                     planner_format_issues=["reasoning_only", "empty_content"] if not i else [],
                     last_response_tokens=73, planner_format_counts={"turns": 7, "invalid_turns": int(i == 0)})
            if i == 2:
                f.pop("planner_format_counts")
            fields[str(uid) + "_0_0"] = f

    queue = NS(kv_batch_put=lambda **kw: None, kv_batch_get=lambda **kw: {"extra_fields": list(fields.values())},
               kv_clear=lambda **kw: fields.clear())
    tu = NS(get_tensordict=lambda x: x, assign_non_tensor_data=lambda *a: None)
    monkeypatch.setitem(sys.modules, "transfer_queue", queue)
    monkeypatch.setitem(sys.modules, "verl.utils", NS(tensordict_utils=tu))
    batch = {"extra_info": np.array([{"env": json.dumps(e)} for e in states], dtype=object)}
    trainer = NS(global_steps=0, config=NS(trainer=NS(validation_data_dir=str(tmp_path))), val_dataloader=[batch],
                 agent_loop_manager=NS(generate_sequences=run),
                 replay_buffer=NS(sample=lambda **kw: (NS(keys=list(fields)), None)))
    metrics = val.validate(trainer)
    report = json.loads((tmp_path / "step_000.json").read_text())
    assert calls == [400] and not fields
    assert metrics["val400/overall/success_rate"] == 397/400
    overall = report["diagnostics"]["overall"]
    assert overall["failure_end_reasons"] == dict(parse=1, budget=1, env=1)
    assert overall["format_failures"] == 1 and overall["format_unknown"] == 1
    assert report["episodes"][0]["planner_format_issues"] == ["reasoning_only", "empty_content"]
    assert report["episodes"][0]["last_response_tokens"] == 73
    assert "val400/overall/format_failure_rate" not in metrics


def test_resume20_stays_single_node(tmp_path):
    env = _package(tmp_path)
    root = tmp_path / "global_step_20"
    root.mkdir()
    env.update(WIGGLE_RESUME_STEP20=str(root), WIGGLE_V2_FRESH_2X8="1")
    shutil.copyfile(PACKAGE / "verify-step20.py", tmp_path / "verify-step20.py")
    sizes = {}
    for i in range(27):
        filename = "transfer_queue/metadata.json" if i == 0 else f"sample_{i}"
        path = root / filename
        path.parent.mkdir(exist_ok=True)
        path.write_text('{"storage_saved":true,"user_metadata":{"global_steps":20}}' if not i else "1")
        sizes[filename] = path.stat().st_size
    (tmp_path / "step20-sizes.json").write_text(json.dumps(sizes))
    (tmp_path / "run.sh").write_text('''set -eu
[[ "$RESUME_FROM" == "$WIGGLE_RESUME_STEP20" && -z "${WIGGLE_V2_FRESH_2X8:-}" ]]
[[ "$WIGGLE_V2_FORMAT" == 1 && "$WIGGLE_VAL400" == 1 && "$WIGGLE_FIX_GRIPPER_RESET" == 1 ]]
[[ "$*" != *trainer.resume_mode=disable* ]]
''')
    p = subprocess.run(["bash", str(tmp_path / "resume20.sh")], env=env, capture_output=True, text=True,
                       check=True, timeout=10)
    assert "STEP20_RESUME_PREFLIGHT_OK" in p.stdout
