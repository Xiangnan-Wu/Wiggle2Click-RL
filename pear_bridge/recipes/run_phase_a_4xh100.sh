#!/usr/bin/env bash
# Phase A: Wiggle-to-Click (v9.8.5b) Click-Space GRPO on 4xH100 (and scale-up to 8xB300 / 32xH200).
#
# Settings aligned 100% with zander (`eval_libero_true_cua.py`) — ZERO train-eval gap:
#   - Fixed views: 512x512 (agentview + sideview), Wrist view: 256x256
#   - Horizon: 16 turns (WIGGLE_MAX_TURNS=16), per-turn cap 8192 tokens, episode budget 40960 tokens
#   - Perception & Tracking: 100% Real zero-calibration Action-Guided SAM 2.1 Hiera-Large (rigid_3pt_guard=True)
#     with hardware GPU EGL rendering (12 warm workers colocated on GPU 3 with 0.40-util Frozen Grounder)
#
# Usage (after `start_ray_4xh100.sh`):
#   WORK_DIR=/data/pear \
#   MODEL=/path/to/Qwen3.5-9B \
#   LIBERO_PYTHON=/path/to/your/libero/bin/python \
#   WIGGLE2CLICK_ROOT=/path/to/RL \
#   SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt \
#   RUN=/data/pear/runs/wiggle_phase_a_4xh100 \
#   bash run_phase_a_4xh100.sh
set -euo pipefail

ROOT=${PEAR_ROOT:-$(cd -L "$(dirname "$0")/../../.." && pwd -P)}
cd "$ROOT"

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?set WORK_DIR (PEAR work dir)}
MODEL=${MODEL:?set MODEL (path to existing Qwen3.5-9B weights)}
RUN=${RUN:?set RUN (output run directory)}
GPU=${GPU:-h100_4gpu}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LIBERO_PYTHON=${LIBERO_PYTHON:-$WORK_DIR/envs/libero/bin/python}
LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-${HOME}/.libero}
WIGGLE2CLICK_ROOT=${WIGGLE2CLICK_ROOT:-$(cd -P "$ROOT/pear/envs/wiggle_libero" && cd ../.. && pwd -P)}

EPISODES=${EPISODES:-$ROOT/pear/envs/wiggle_libero/configs/libero_gso_all.json}
VAL_EPISODES=${VAL_EPISODES:-$ROOT/pear/envs/wiggle_libero/configs/libero_goal_val.json}
TOOL_CONFIG=${TOOL_CONFIG:-$ROOT/pear/envs/wiggle_libero/configs/tool_config.yaml}

STEPS=${STEPS:-500}
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-16}
N=${N:-8}
MAX_PROMPT=${MAX_PROMPT:-4096}
# 16 turns x (512+512+256 = 576 img tok + ~100 text tok + up to 2048 CoT/JSON) -> 40960 episode response budget
MAX_RESPONSE=${MAX_RESPONSE:-40960}

# Wiggle-to-Click env parameters (100% zander-aligned, real SAM 2.1 + GPU EGL on GPU 3)
export WIGGLE_MAX_TURNS=${WIGGLE_MAX_TURNS:-16}
export WIGGLE_MAX_TURN_TOKENS=${WIGGLE_MAX_TURN_TOKENS:-8192}
export WIGGLE_RENDER_SIZE=${WIGGLE_RENDER_SIZE:-512}
export WIGGLE_WRIST_RENDER_SIZE=${WIGGLE_WRIST_RENDER_SIZE:-256}
export WIGGLE_RESPONSE_BUDGET=${WIGGLE_RESPONSE_BUDGET:-$MAX_RESPONSE}
export WIGGLE_SESSION_CAP=${WIGGLE_SESSION_CAP:-12}
SAVE_FREQ=${SAVE_FREQ:-10}
export WIGGLE_GROUNDER_URL=${WIGGLE_GROUNDER_URL:-http://127.0.0.1:18100/v1}
export WIGGLE_GROUNDER_MODEL=${WIGGLE_GROUNDER_MODEL:-qwen35-9b}
# Phase A uses deterministic Frozen Grounder (T=0.0); Phase B.1 joint GRPO sets WIGGLE_JOINT_GROUNDER=1 & T=1.0.
export WIGGLE_GROUNDER_TEMPERATURE=${WIGGLE_GROUNDER_TEMPERATURE:-0.0}
export WIGGLE_JOINT_GROUNDER=${WIGGLE_JOINT_GROUNDER:-0}
export WIGGLE_GROUNDER_ADV_SCALE=${WIGGLE_GROUNDER_ADV_SCALE:-1.5}
export WIGGLE_MAX_GROUNDER_SUBTRAJS=${WIGGLE_MAX_GROUNDER_SUBTRAJS:-12}
export ACTOR_LR=${ACTOR_LR:-1e-6}
export WIGGLE_ADAPTIVE_SAMPLING=${WIGGLE_ADAPTIVE_SAMPLING:-1}
export WIGGLE_ADAPTIVE_ALPHA=${WIGGLE_ADAPTIVE_ALPHA:-0.5}
export WIGGLE_ADAPTIVE_BETA=${WIGGLE_ADAPTIVE_BETA:-1.5}
export WIGGLE_ADAPTIVE_FLOOR=${WIGGLE_ADAPTIVE_FLOOR:-0.06}
export WIGGLE_ADAPTIVE_WINDOW=${WIGGLE_ADAPTIVE_WINDOW:-8}
export WIGGLE_ADAPTIVE_WARMUP_GROUPS=${WIGGLE_ADAPTIVE_WARMUP_GROUPS:-2}
export WIGGLE_ADAPTIVE_INIT_STATS=${WIGGLE_ADAPTIVE_INIT_STATS:-}
export WIGGLE_TRACKER_TYPE=${WIGGLE_TRACKER_TYPE:-sam2}
export SAM2_CHECKPOINT=${SAM2_CHECKPOINT:-$WIGGLE2CLICK_ROOT/weights/sam2.1_hiera_large.pt}
export WIGGLE_SAM2_GPUS=${WIGGLE_SAM2_GPUS:-3}
export WIGGLE_GROUNDING_MODE=${WIGGLE_GROUNDING_MODE:-frozen_grounder}
export WIGGLE_WILDCAM=${WIGGLE_WILDCAM:-0}
export WIGGLE_CAMERA_KICK=${WIGGLE_CAMERA_KICK:-0}
export WIGGLE_EXTRA_PYTHONPATH=${WIGGLE_EXTRA_PYTHONPATH:-}

# Verified ResearchBoost-Agent rollout engine optimizations (2.077x verified on 2xH100 16-worker judge, Tier N1)
export WIGGLE_SKIP_UNUSED_CAM_OBS=${WIGGLE_SKIP_UNUSED_CAM_OBS:-1}
export WIGGLE_SAM2_BF16_CACHE=${WIGGLE_SAM2_BF16_CACHE:-1}
export WIGGLE_SAM2_BATCH_COMPILE_ENC=${WIGGLE_SAM2_BATCH_COMPILE_ENC:-1}
export WIGGLE_SAM2_CUDNN_SDPA=${WIGGLE_SAM2_CUDNN_SDPA:-1}
export WIGGLE_SAM2_BATCH_TRACK=${WIGGLE_SAM2_BATCH_TRACK:-1}
export WIGGLE_REUSE_MUJOCO_ENV=${WIGGLE_REUSE_MUJOCO_ENV:-1}
export WIGGLE_SAM2_CUDAGRAPH_ENC=${WIGGLE_SAM2_CUDAGRAPH_ENC:-1}
export WIGGLE_SAM2_FAST_MEM_ATTN=${WIGGLE_SAM2_FAST_MEM_ATTN:-1}
export WIGGLE_SAM2_FAST_MEM_KV=${WIGGLE_SAM2_FAST_MEM_KV:-1}
export WIGGLE_FAST_MUJOCO_STEP=${WIGGLE_FAST_MUJOCO_STEP:-1}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$WORK_DIR/cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$WORK_DIR/cache/triton}

LOGGER=${LOGGER:-'["console","file","tensorboard"]'}
# ---- end user-adjustable ----

MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
# shellcheck source=./qwen3_5_9b.sh
source "$(dirname "$0")/qwen3_5_9b.sh"

# Up to (16 turns + initial obs) * 3 views = 51 images -> allow 64 safely
LIMIT_IMAGES=${LIMIT_IMAGES:-64}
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
  actor_rollout_ref.actor.optim.lr="$ACTOR_LR"
)

TRAINER_ARGS=(
  run_dir="$RUN_DIR"
  trainer.n_gpus_per_node="$TRAINER_GPUS_PER_NODE"
  trainer.nnodes="$TRAINER_NNODES"
  trainer.validation_data_dir="$RUN/val_dumps"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  trainer.save_freq="$SAVE_FREQ"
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
  "$ENV_VAR.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC:$WIGGLE2CLICK_ROOT'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH='$RUN/metrics_$START_TIME.jsonl'"
  "$ENV_VAR.LIBERO_CONFIG_PATH='$LIBERO_CONFIG_PATH'"
  "$ENV_VAR.LIBERO_PYTHON='$LIBERO_PYTHON'"
  "$ENV_VAR.WIGGLE2CLICK_ROOT='$WIGGLE2CLICK_ROOT'"
  "$ENV_VAR.WIGGLE_GROUNDER_URL='$WIGGLE_GROUNDER_URL'"
  "$ENV_VAR.WIGGLE_GROUNDER_MODEL='$WIGGLE_GROUNDER_MODEL'"
  "$ENV_VAR.WIGGLE_GROUNDER_TEMPERATURE='$WIGGLE_GROUNDER_TEMPERATURE'"
  "$ENV_VAR.WIGGLE_JOINT_GROUNDER='$WIGGLE_JOINT_GROUNDER'"
  "$ENV_VAR.WIGGLE_GROUNDER_ADV_SCALE='$WIGGLE_GROUNDER_ADV_SCALE'"
  "$ENV_VAR.WIGGLE_MAX_GROUNDER_SUBTRAJS='$WIGGLE_MAX_GROUNDER_SUBTRAJS'"
  "$ENV_VAR.WIGGLE_ADAPTIVE_SAMPLING='$WIGGLE_ADAPTIVE_SAMPLING'"
  "$ENV_VAR.WIGGLE_ADAPTIVE_ALPHA='$WIGGLE_ADAPTIVE_ALPHA'"
  "$ENV_VAR.WIGGLE_ADAPTIVE_BETA='$WIGGLE_ADAPTIVE_BETA'"
  "$ENV_VAR.WIGGLE_ADAPTIVE_FLOOR='$WIGGLE_ADAPTIVE_FLOOR'"
  "$ENV_VAR.WIGGLE_ADAPTIVE_WINDOW='$WIGGLE_ADAPTIVE_WINDOW'"
  "$ENV_VAR.WIGGLE_ADAPTIVE_WARMUP_GROUPS='$WIGGLE_ADAPTIVE_WARMUP_GROUPS'"
  "$ENV_VAR.WIGGLE_ADAPTIVE_INIT_STATS='$WIGGLE_ADAPTIVE_INIT_STATS'"
  "$ENV_VAR.WIGGLE_TRACKER_TYPE='$WIGGLE_TRACKER_TYPE'"
  "$ENV_VAR.SAM2_CHECKPOINT='$SAM2_CHECKPOINT'"
  "$ENV_VAR.WIGGLE_SAM2_GPUS='$WIGGLE_SAM2_GPUS'"
  "$ENV_VAR.WIGGLE_GROUNDING_MODE='$WIGGLE_GROUNDING_MODE'"
  "$ENV_VAR.WIGGLE_MAX_TURNS='$WIGGLE_MAX_TURNS'"
  "$ENV_VAR.WIGGLE_MAX_TURN_TOKENS='$WIGGLE_MAX_TURN_TOKENS'"
  "$ENV_VAR.WIGGLE_RESPONSE_BUDGET='$WIGGLE_RESPONSE_BUDGET'"
  "$ENV_VAR.WIGGLE_SESSION_CAP='$WIGGLE_SESSION_CAP'"
  "$ENV_VAR.WIGGLE_RENDER_SIZE='$WIGGLE_RENDER_SIZE'"
  "$ENV_VAR.WIGGLE_WRIST_RENDER_SIZE='$WIGGLE_WRIST_RENDER_SIZE'"
  "$ENV_VAR.WIGGLE_WILDCAM='$WIGGLE_WILDCAM'"
  "$ENV_VAR.WIGGLE_CAMERA_KICK='$WIGGLE_CAMERA_KICK'"
  "$ENV_VAR.WIGGLE_EXTRA_PYTHONPATH='$WIGGLE_EXTRA_PYTHONPATH'"
  "$ENV_VAR.WIGGLE_SKIP_UNUSED_CAM_OBS='$WIGGLE_SKIP_UNUSED_CAM_OBS'"
  "$ENV_VAR.WIGGLE_SAM2_BF16_CACHE='$WIGGLE_SAM2_BF16_CACHE'"
  "$ENV_VAR.WIGGLE_SAM2_BATCH_COMPILE_ENC='$WIGGLE_SAM2_BATCH_COMPILE_ENC'"
  "$ENV_VAR.WIGGLE_SAM2_CUDNN_SDPA='$WIGGLE_SAM2_CUDNN_SDPA'"
  "$ENV_VAR.WIGGLE_SAM2_BATCH_TRACK='$WIGGLE_SAM2_BATCH_TRACK'"
  "$ENV_VAR.WIGGLE_REUSE_MUJOCO_ENV='$WIGGLE_REUSE_MUJOCO_ENV'"
  "$ENV_VAR.WIGGLE_SAM2_CUDAGRAPH_ENC='$WIGGLE_SAM2_CUDAGRAPH_ENC'"
  "$ENV_VAR.WIGGLE_SAM2_FAST_MEM_ATTN='$WIGGLE_SAM2_FAST_MEM_ATTN'"
  "$ENV_VAR.WIGGLE_SAM2_FAST_MEM_KV='$WIGGLE_SAM2_FAST_MEM_KV'"
  "$ENV_VAR.WIGGLE_FAST_MUJOCO_STEP='$WIGGLE_FAST_MUJOCO_STEP'"
  "$ENV_VAR.TORCHINDUCTOR_CACHE_DIR='$TORCHINDUCTOR_CACHE_DIR'"
  "$ENV_VAR.TRITON_CACHE_DIR='$TRITON_CACHE_DIR'"
  "$ENV_VAR.NO_PROXY='127.0.0.1,localhost'"
)

mkdir -p "$RUN"
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear_wiggle}
mkdir -p -m 700 "$LOCAL_DIR"
if [ -f "$ROOT/scripts/gpu_process_variables.sh" ]; then
  # shellcheck source=/dev/null
  source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
fi
CUDA_COMPAT_DIR=${CUDA_COMPAT_DIR:-$WORK_DIR/cuda-compat-13-0/usr/local/cuda-13.0/compat}
if [ -d "$CUDA_COMPAT_DIR" ]; then
  export LD_LIBRARY_PATH="$CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  RAY_ARGS+=("$ENV_VAR.LD_LIBRARY_PATH='$LD_LIBRARY_PATH'")
fi
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export PEAR_LOG_DIR
export WANDB_DIR=$RUN
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC:$WIGGLE2CLICK_ROOT${PYTHONPATH:+:$PYTHONPATH}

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
