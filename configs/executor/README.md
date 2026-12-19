# Executor stability: offline ablations

The baseline uses the 8×B300 recipe and the V0 executor. No training launcher is invoked here. Use a separate LIBERO + SAM2 environment with the same PEAR patch chain as the archived run. Run from the repository root. Do not apply the PEAR patch on top of an already patched checkout.

|Variable (prefix WIGGLE_)|Default|Effect|
|---|---|---|
|FIX_GRIPPER_RESET|0|Panda command accumulator restored after set_init_state, before settle. Does not disable pooling.|
|DETERMINISTIC_REANCHOR|0|Deterministic position/flow starts and fingertip correspondence in initial discovery and re-lock.|
|VALIDATE_JACOBIAN|0|shadow records return-leg evidence without altering the chosen J. 1 also gates the refreshed translation map, permits one extra translation probe per command and blocks unverified steering.|
|VERIFY_CONVERGENCE|0|For an apparent convergence without 3-axis support, retry one stationary frame per command. A still ambiguous endpoint is low_confidence; no forced episode end or gripper change.|
|SERVO_FEEDBACK_V2|0|Switch the Planner-facing legacy budget/low-confidence text separately. Structured counters and exit reasons are authoritative.|
|EXECUTOR_LOG|light|light: numeric per-action evidence; detail: also keypoints, J and dx; off: suppress the executor payload. Simulator poses and optional frames are captured only by the offline replay program.|

Use an isolated shell, e.g.:

```bash
export PYTHONPATH="$PWD:$PWD/pear_bridge:$LIBERO_ROOT:$PEAR_ROOT"
export WIGGLE_REUSE_MUJOCO_ENV=1 WIGGLE_PURE_AIR_AVOIDANCE=1 WIGGLE_DISABLE_EPIPOLAR_OVERLAY=1 WIGGLE_MAX_TURNS=24
set -a
source configs/executor/V3.env
set +a
python -B scripts/executor_replay.py --case 0 --history --repeat-images --output history.jsonl
python -B scripts/executor_replay.py --case -1 --output ten.jsonl
WIGGLE_EXECUTOR_LOG=detail python -B scripts/executor_replay.py --case 9 --frames-dir frames --output detail.jsonl
python -B scripts/benchmark_executor.py --loops 100
python -B scripts/executor_stats.py --calls calls.jsonl --end-log main.log --output strata
```

The tests use a fresh patched PEAR copy via WIGGLE_TEST_PEAR_ROOT. For default tests do not set the deployment-specific pure-air prompt or 24-turn override. Existing tests explicitly check the library's 16-turn default and its default prompt.

V0 disables all behavior changes. V1 resets only the Panda accumulator, V2 makes discovery deterministic, V3 combines both. V4 adds rejection, V5 adds convergence verification. shadow.env is V3 with J diagnostics. The controller and model protocol are shared between tasks. None of these files sets a global exploration seed.

## Step20 paired monitor (manual, not scheduled)

```bash
python scripts/paired_executor_eval.py --candidate V5
# Only after separately preparing an isolated Step20 HF export and server:
python scripts/paired_executor_eval.py --candidate V5 --execute --url "$DEDICATED_V1_URL" --model "$EXPORTED_HF_PATH" --output "$NEW_OUTPUT_DIR"
```

The first command checks only the frozen manifest and source. The second runs 400+400 episodes locally, never submits to AIDI. Use a clean LIBERO environment, correct EGL device, SAM2_CHECKPOINT and PYTHONPATH as above. The dedicated vLLM server must advertise the exact absolute HF export path containing the source label `wiggle-v0` and `global_step_20` as distinct components and preserve raw thinking delimiters. Check the provenance of that export independently: a path is not a weight digest. The same immutable server must serve both roles and both arms. Independent processes, same sorted states, 24 turns, stateless strict Planner, fresh observation, greedy validation (not RL temperatures). This standalone client does not emulate distributed PEAR scheduling. Partial or duplicate sets are refused. A new output directory is required.

Recompute with python scripts/executor_stats.py --paired V0.jsonl V5.jsonl --output comparison. The first and subsequent empty fractions use close actions with measurable gap. The P95 uses the nearest rank among finite last control errors. Phase rates count completed controller phases, not episodes. Serial throughput is 3600 × episodes / summed episode seconds including open and close, excluding server startup. Paired SR flips are counts. Pair evidence is a separate diagnostic, never a replacement for joint_grounder trainer metrics. A raw residual tests consistency under the estimated J, not independently calibrated target correctness.

Rollback: load V0.env in a fresh process to retain observability, or create a separate detached worktree at the baseline commit and restore the archived PEAR stack for byte-identical code. Do not change a live job.
