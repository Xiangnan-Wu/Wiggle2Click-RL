# RL2 Planner output format

## Baseline and scope

The first 3e-6 job used Wiggle2Click `bdf253eb2cd0e499bf07dafc0915bdaba3468492` (`origin/feat/sft-full-then-rl-8xb300`), PEAR `fc504883a58c78e8e78bf12bbd0f548913292b1b`, and the staged verl tip `26c7e53db3c202cfc20420ac5ba9937a69889255`. The rollout was stateless with separate Planner sub-trajectories, vLLM, outcome GRPO, and DAPO filtering on episode reward. The fixed LIBERO eval entry point is `eval_pure_air_1000ep_pool.py`.

- In old RL, `rpartition("</think>")[2]` returned the full decoded completion if the marker was absent. The extractor then searched that text for a JSON action. In old fixed eval, `content or reasoning` could directly select reasoning, and a second non-thinking request could also salvage a failed turn.
- The new mode is scoped to the stateless LIBERO Planner and fixed LIBERO evaluation. Grounder parsing, environment reward, checkpoints, and already-submitted job packages are unchanged. The SFT and RFT paths are not switched to this policy.

## Switches and behavior

Set `WIGGLE_PLANNER_FORMAT_MODE=strict` for a future run of `run_8xb300.sh` and for its corresponding `eval_libero_full_8xb300.sh` evaluation. The default `compat` keeps the original execution behavior and only adds diagnostics. Use separate evaluation output directories for the two modes.

In strict mode both paths pass the raw Qwen completion, preserving its thinking delimiters, to one parser. The assistant prompt can already contain `<think>`; the sampled completion must include the closing `</think>`. Only one complete JSON object after that marker is accepted, either bare or in one `json` fence. Prose around it, partial fences, trailing commas, duplicate keys, multiple actions, non-finite JSON numbers and non-actions are rejected. The existing five-primitive validation is reused. The simulator does not re-extract JSON from an already decoded strict action. A format error ends the rollout/eval episode without executing the rejected action or switching to non-thinking. An explicit `length` finish is rejected even if the visible prefix looks like a complete action. The strict vLLM eval launcher disables the server-side reasoning splitter to avoid losing boundary evidence.

The PEAR bridge installs one registered verl patch that preserves vLLM's actual `stop`/`length` through partial generation. Its application is restricted to the isolated, clean staged checkout and verified by the usual `checkout_verl.sh --check`. No sampler stop/abort protocol is changed.

## Credit assignment and telemetry

This section describes the original strict format penalty. The [V2 launcher](../deploy/aidi/README.md) can also preserve stronger negative advantages.

DAPO continues judging each session by its final environment outcome. A zero-variance group is retained in strict mode only if it contains a format-invalid Planner turn with generated tokens. Valid flat groups still filter normally. After group normalization and the episode-advantage broadcast, both advantage paths replace only a flagged Planner row with `-WIGGLE_PLANNER_FORMAT_PENALTY × response_mask` (`0.25` by default, configurable in `(0, 1]`). Good turns and Grounder rows keep their existing advantage. No fake token, altered outcome reward, or penalty for padding is introduced. This also handles a winning session containing an earlier invalid row, should a retry policy be added later. Normal off-policy filtering and actor clipping can still reduce or mask the resulting update.

`training/planner_format/<suite>/...` counts all judged turns once, before DAPO eviction, and reports total turns, invalid turns, reason counts, observed thinking boundaries, known finish reasons, and flat groups kept. `penalized_rows` counts bad rows in the selected optimization batch, not merely those sampled. Eval writes counters in each episode result and aggregates by mode, suite and overall. An eval compat retry is a separate generation in the denominator. Reasons can overlap. A stripped or unrecorded delimiter/finish reason cannot be reconstructed: use the boundary and finish coverage counters, rather than treating missing evidence as a pass or as a truncation.

## Verification and limitations

Run the CPU regression suite with `WIGGLE_TEST_PEAR_ROOT` pointing at a separately patched PEAR checkout:

```sh
CUDA_VISIBLE_DEVICES='' WIGGLE_TEST_PEAR_ROOT=/path/to/isolated/pear \
  python -m pytest -q -p no:cacheprovider tests/test_planner_format.py
```

Coverage includes strict and compatibility parsing, rollout-vs-fixed-eval routing, known truncation, DAPO filtering/deduplication, and parity of jagged fast/fallback advantages on flat and rescued sessions.

Strict evaluation can score lower than compatibility evaluation because it removes salvage behavior. More malformed responses can reserve more of the normalized batch for format-only learning; long failed completions can contribute more tokens. Keep token limits, sampling settings, and evaluation task sets fixed when comparing modes. CPU regression and replay do not establish B300 throughput, a live policy gradient, or the effect on second-round success rate.
