#!/usr/bin/env bash
# Controlled Baseline (A.4): PEAR native 3D-Pose GRPO on the EXACT same 4xH100 + Qwen3.5-9B + LIBERO tasks.
# Everything is held strictly identical to `run_phase_a_4xh100.sh` except `TOOL_CONFIG` (stock PEAR `LiberoEnv`).
set -euo pipefail

ROOT=${PEAR_ROOT:-$(cd -L "$(dirname "$0")/../../.." && pwd -P)}
cd "$ROOT"

WORK_DIR=${WORK_DIR:?set WORK_DIR (PEAR work dir)}
MODEL=${MODEL:?set MODEL (path to existing Qwen3.5-9B weights)}
RUN=${RUN:?set RUN (output run directory)}
GPU=${GPU:-h100_4gpu}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LIBERO_PYTHON=${LIBERO_PYTHON:-$WORK_DIR/envs/libero/bin/python}
LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-${HOME}/.libero}
LIBERO_MESA_DIR=${LIBERO_MESA_DIR:-$WORK_DIR/envs/mesa}

EPISODES=${EPISODES:-$ROOT/pear/envs/libero/configs/libero_gso_all.json}
VAL_EPISODES=${VAL_EPISODES:-$ROOT/pear/envs/libero/configs/libero_goal_val.json}
TOOL_CONFIG=$ROOT/pear/envs/libero/configs/tool_config.yaml

STEPS=${STEPS:-500}
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-16}
N=${N:-8}
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-32768}
LOGGER=${LOGGER:-'["console","file","tensorboard"]'}

MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
# shellcheck source=./qwen3_5_9b.sh
source "$(dirname "$0")/qwen3_5_9b.sh"

IMAGE_TOKENS=$(model_image_tokens 512 512)
LIMIT_IMAGES=$((MAX_MODEL_LEN / IMAGE_TOKENS))
VERL_SRC=$ROOT/3rdparty/verl/src
RUN_DIR=$(readlink -m "$RUN")
PEAR_LOG_DIR=$RUN_DIR/sim
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)

DATA_ARGS=(
  "data.train_files=[$EPISODES]"
  "data.val_files=[$VAL_EPISODES]"
  data.max_prompt_length="$MAX_PROMPT"
  data.max_response_length="$MAX_RESPONSE"
  data.train_batch_size="$BATCH"
)

ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES"
  actor_rollout_ref.rollout.n_gpus_per_node="$ROLLOUT_GPUS_PER_NODE"
  actor_rollout_ref.rollout.n="$N"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
)

ACTOR_ARGS=(
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH"
)

TRAINER_ARGS=(
  run_dir="$RUN_DIR"
  trainer.n_gpus_per_node="$TRAINER_GPUS_PER_NODE"
  trainer.nnodes="$TRAINER_NNODES"
  trainer.validation_data_dir="$RUN/val_dumps"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  trainer.logger="$LOGGER"
  trainer.experiment_name="$(basename "$RUN")"
  trainer.default_local_dir="$RUN/ckpt"
  hydra.run.dir="$RUN/hydra/$START_TIME"
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA"
)

ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
EXTERNAL_MODULES=pear.rollout.server,$MODEL_MODULES
RAY_ARGS=(
  "$ENV_VAR.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  "$ENV_VAR.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH=$RUN/metrics_$START_TIME.jsonl"
  "$ENV_VAR.LIBERO_CONFIG_PATH=$LIBERO_CONFIG_PATH"
  "$ENV_VAR.LIBERO_PYTHON=$LIBERO_PYTHON"
  "$ENV_VAR.LIBERO_MESA_DIR=$LIBERO_MESA_DIR"
)

mkdir -p "$RUN"
if [ -f "$ROOT/scripts/gpu_process_variables.sh" ]; then
  # shellcheck source=/dev/null
  source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
fi
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export PEAR_LOG_DIR
export WANDB_DIR=$RUN
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}

bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check | tee -a "$RUN/train.log"

"$VERL_ENV/bin/python" -m pear.monitor.progress_panel \
  --target $((BATCH * N)) \
  --group "$N" \
  --run "$RUN" \
  --json \
  >> "$RUN/progress.log" 2>&1 &
PROGRESS_PID=$!
trap 'kill "$PROGRESS_PID" 2> /dev/null || true' EXIT

"$VERL_ENV/bin/python" -m pear.trainer.main \
  "${DATA_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${MODEL_ROLLOUT_ARGS[@]}" \
  "${MODEL_TRAINING_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${ACTOR_ARGS[@]}" \
  "${TRAINER_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN/train.log"
