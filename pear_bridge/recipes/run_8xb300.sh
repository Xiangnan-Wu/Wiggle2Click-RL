#!/usr/bin/env bash
# High-speed single-node 8xB300 (288 GB HBM3e/GPU) RL launcher for Wiggle-to-Click (v9.8.5b) x PEAR GRPO.
#
# Does NOT check or assert GPU model names — launches immediately with 8xB300 high-throughput defaults:
#   - GPUs 0-3 (4 GPUs): FSDP2 Trainer (FSDP=4, Ulysses SP=4, FA4, TOK_PER_GPU=69632, optimizer in HBM)
#                        + Hybrid Rollout vLLM replicas when HYBRID_ENGINE=1 (8x TP=1 vLLM engines total!)
#   - GPUs 4-7 (4 GPUs): 4x Always-On Standalone TP=1 vLLM Rollout (0.62 util ~= 178 GB/GPU)
#                        + 64x Warm SAM 2.1 Hiera-Large + Hardware MuJoCo EGL Workers (16/GPU ~= 56 GB/GPU)
#   - Default RL Mode:   Phase B.1 Joint Planner + Grounder GRPO (WIGGLE_JOINT_GROUNDER=1, T=1.0, adv_scale=2.5)
#                        with uniform task sampling (WIGGLE_ADAPTIVE_SAMPLING=0; DAPO filter_groups on), BATCH=32, N=8, LR=2e-6, KL=0.002.
#   - Optional Modes:
#       * Phase A (Frozen Grounder):  WIGGLE_JOINT_GROUNDER=0 WIGGLE_GROUNDER_TEMPERATURE=0.0 START_GROUNDER=1
#       * Pure Separate-Async (4+4):  HYBRID_ENGINE=0
#       * Warm-start + reset Adam:    RESUME_FROM=/path/to/global_step_K RESET_OPTIMIZER=1
#
# Usage (one command — auto-starts local 8-GPU Ray head if not already running):
#   PEAR_ROOT=/data/pear_repo \
#   WORK_DIR=/data/pear_work \
#   MODEL=/path/to/Qwen3.5-9B \
#   LIBERO_PYTHON=/path/to/libero/.venv/bin/python \
#   SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt \
#   RUN=/data/pear_work/runs/wiggle_b300_b1_v1 \
#     bash pear_bridge/recipes/run_8xb300.sh
set -euo pipefail

SCRIPT_DIR=$(cd -P "$(dirname "$0")" && pwd -P)
WIGGLE2CLICK_ROOT=${WIGGLE2CLICK_ROOT:-$(cd -P "$SCRIPT_DIR/../.." && pwd -P)}

if [ -z "${PEAR_ROOT:-}" ]; then
  CAND_ROOT=$(cd -L "$(dirname "$0")/../../.." && pwd -P)
  if [ -d "$CAND_ROOT/pear" ]; then
    PEAR_ROOT=$CAND_ROOT
  else
    echo "[run_8xb300] ERROR: set PEAR_ROOT to your mit-han-lab/pear checkout." >&2
    exit 1
  fi
fi
ROOT=$PEAR_ROOT
cd "$ROOT"

# ---- user-adjustable paths ----
WORK_DIR=${WORK_DIR:?set WORK_DIR (PEAR work dir containing envs/verl)}
MODEL=${MODEL:?set MODEL (path to Qwen3.5-9B weights)}
RUN=${RUN:?set RUN (output run directory)}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LIBERO_PYTHON=${LIBERO_PYTHON:-$WORK_DIR/envs/libero/bin/python}
LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-${HOME}/.libero}
SAM2_CHECKPOINT=${SAM2_CHECKPOINT:-$WIGGLE2CLICK_ROOT/weights/sam2.1_hiera_large.pt}

EPISODES=${EPISODES:-$ROOT/pear/envs/wiggle_libero/configs/libero_gso_all.json}
VAL_EPISODES=${VAL_EPISODES:-$ROOT/pear/envs/wiggle_libero/configs/libero_goal_val.json}
TOOL_CONFIG=${TOOL_CONFIG:-$ROOT/pear/envs/wiggle_libero/configs/tool_config.yaml}

# ---- 8xB300 hardware & topology defaults (no GPU model assertion!) ----
export GPU=${GPU:-b300_8gpu}
export HYBRID_ENGINE=${HYBRID_ENGINE:-1}
export RAY_GPUS=${RAY_GPUS:-0,1,2,3,4,5,6,7}
export TRAINER_NNODES=${TRAINER_NNODES:-1}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
export TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-4}
export ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-4}
export AUTO_START_RAY=${AUTO_START_RAY:-1}
export RESTART_RAY=${RESTART_RAY:-0}

# Standalone Rollout GPUs (4,5,6,7): 0.50 util (~144 GB) + 24 SAM2/EGL workers (~84 GB) = ~228/288 GB
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.50}
# Hybrid Rollout on Trainer GPUs (0,1,2,3): 0.72 util (~207 GB) leaves 81 GB headroom for HBM Adam states
export HYBRID_GPU_MEM_UTIL=${HYBRID_GPU_MEM_UTIL:-0.72}
# On 288 GB HBM3e, keep optimizer in HBM; offload FSDP params (~9 GB/GPU) only in hybrid mode for clean vLLM handoff
if [ "$HYBRID_ENGINE" = "1" ]; then
  export PARAM_OFFLOAD=${PARAM_OFFLOAD:-True}
else
  export PARAM_OFFLOAD=${PARAM_OFFLOAD:-False}
fi
export OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-False}
export OPTIMIZER_OFFLOAD_STEP=${OPTIMIZER_OFFLOAD_STEP:-False}
export ACTIVATION_OFFLOAD=${ACTIVATION_OFFLOAD:-False}

# ---- RL training & curriculum hyperparameters ----
STEPS=${STEPS:-500}
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-32}
N=${N:-8}
MAX_PROMPT=${MAX_PROMPT:-4096}
# Stateless single-turn Planner (Option 1): each Planner turn sees ONLY [system, latest 3 views + Execution history],
# 100% matching single-turn SFT & Eval (zero 30-48 image multi-turn context drift, ~3.7x vLLM KV capacity, 24 turns safe!)
export WIGGLE_STATELESS_PLANNER=${WIGGLE_STATELESS_PLANNER:-1}
export WIGGLE_PLANNER_FORMAT_MODE=${WIGGLE_PLANNER_FORMAT_MODE:-compat}
export WIGGLE_PLANNER_FORMAT_PENALTY=${WIGGLE_PLANNER_FORMAT_PENALTY:-0.25}
case "$WIGGLE_PLANNER_FORMAT_MODE" in
  compat) ;;
  strict) [ "$WIGGLE_STATELESS_PLANNER" = 1 ] || { echo "Strict Planner requires stateless turns" >&2; exit 1; } ;;
  *) echo "Unknown WIGGLE_PLANNER_FORMAT_MODE: $WIGGLE_PLANNER_FORMAT_MODE" >&2; exit 1 ;;
esac
if [ "$WIGGLE_STATELESS_PLANNER" = "1" ]; then
  MAX_RESPONSE=${MAX_RESPONSE:-8192}
  export WIGGLE_MAX_TURNS=${WIGGLE_MAX_TURNS:-24}
  LIMIT_IMAGES=${LIMIT_IMAGES:-16}
else
  # Legacy full multi-turn: 16 turns x (512+512+256 = 576 img tok + text + up to 2048 CoT/JSON) -> 40960 budget
  MAX_RESPONSE=${MAX_RESPONSE:-40960}
  export WIGGLE_MAX_TURNS=${WIGGLE_MAX_TURNS:-16}
  LIMIT_IMAGES=${LIMIT_IMAGES:-64}
fi
SAVE_FREQ=${SAVE_FREQ:-5}
MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-2}
export ACTOR_LR=${ACTOR_LR:-2e-6}
export ACTOR_ENTROPY_COEFF=${ACTOR_ENTROPY_COEFF:-0.0}
export ACTOR_USE_KL_LOSS=${ACTOR_USE_KL_LOSS:-True}
export ACTOR_KL_LOSS_COEFF=${ACTOR_KL_LOSS_COEFF:-0.002}
export ACTOR_KL_LOSS_TYPE=${ACTOR_KL_LOSS_TYPE:-low_var_kl}
# Unified rollout temperature shared by Planner vLLM, Joint Grounder proxy, AND Trainer IS/score-centering!
export ROLLOUT_TEMP=${ROLLOUT_TEMP:-1.0}

# Phase B.1 Joint Planner + Grounder GRPO defaults (set WIGGLE_JOINT_GROUNDER=0 for Phase A Frozen Grounder)
# Verified default:
#   - WIGGLE_PURE_AIR_AVOIDANCE=0 keeps standard hover_meters=0.11 + PURE_SYSTEM_PROMPT (zero-shot 40% vs 0% cold-start cliff)
#     (set WIGGLE_PURE_AIR_AVOIDANCE=1 explicitly to opt into experimental straight-line air_target avoidance)
#   - WIGGLE_GROUNDER_FORMAT=hybrid uses native bbox_2d for solid entities (0.9cm accuracy) & point_2d for air points
#   - WIGGLE_GROUNDER_TEMPERATURE=1.0 aligns 1:1 with trainer rollout.temperature=1.0 (unbiased score_centering)
export WIGGLE_PURE_AIR_AVOIDANCE=${WIGGLE_PURE_AIR_AVOIDANCE:-0}
export WIGGLE_SHAPED_SUCCESS_REWARD=${WIGGLE_SHAPED_SUCCESS_REWARD:-$WIGGLE_PURE_AIR_AVOIDANCE}
export WIGGLE_JOINT_GROUNDER=${WIGGLE_JOINT_GROUNDER:-1}
if [ "$WIGGLE_JOINT_GROUNDER" = "1" ]; then
  export WIGGLE_GROUNDER_TEMPERATURE=${WIGGLE_GROUNDER_TEMPERATURE:-$ROLLOUT_TEMP}
  export START_GROUNDER=${START_GROUNDER:-0}
else
  export WIGGLE_GROUNDER_TEMPERATURE=${WIGGLE_GROUNDER_TEMPERATURE:-0.0}
  export START_GROUNDER=${START_GROUNDER:-1}
fi
export WIGGLE_GROUNDER_FORMAT=${WIGGLE_GROUNDER_FORMAT:-hybrid}
export WIGGLE_GROUNDER_ADV_SCALE=${WIGGLE_GROUNDER_ADV_SCALE:-2.5}
export WIGGLE_MAX_GROUNDER_SUBTRAJS=${WIGGLE_MAX_GROUNDER_SUBTRAJS:-12}
export WIGGLE_DISABLE_EPIPOLAR_OVERLAY=${WIGGLE_DISABLE_EPIPOLAR_OVERLAY:-$WIGGLE_JOINT_GROUNDER}
export WIGGLE_GROUNDER_EPI_GATING=${WIGGLE_GROUNDER_EPI_GATING:-1}
export WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE=${WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE:-0.05}
export WIGGLE_GROUNDER_EPI_PENALTY=${WIGGLE_GROUNDER_EPI_PENALTY:-0.65}
export WIGGLE_GROUNDER_PARSE_PENALTY=${WIGGLE_GROUNDER_PARSE_PENALTY:-1.0}
export WIGGLE_GROUNDER_EPI_TAU=${WIGGLE_GROUNDER_EPI_TAU:-0.22}
export WIGGLE_GROUNDER_ADV_MEAN_CAP=${WIGGLE_GROUNDER_ADV_MEAN_CAP:-0.0}
export WIGGLE_GROUNDER_URL=${WIGGLE_GROUNDER_URL:-http://127.0.0.1:18100/v1}
export WIGGLE_GROUNDER_MODEL=${WIGGLE_GROUNDER_MODEL:-qwen35-9b}

# Online Adaptive Difficulty Sampling: OFF by default for clean uniform task sampling & unskewed training curves
# (DAPO zero-variance filter_groups stays enabled; opt in later with WIGGLE_ADAPTIVE_SAMPLING=1 if easy tasks saturate)
export WIGGLE_ADAPTIVE_SAMPLING=${WIGGLE_ADAPTIVE_SAMPLING:-0}
export WIGGLE_ADAPTIVE_ALPHA=${WIGGLE_ADAPTIVE_ALPHA:-0.5}
export WIGGLE_ADAPTIVE_BETA=${WIGGLE_ADAPTIVE_BETA:-1.5}
export WIGGLE_ADAPTIVE_FLOOR=${WIGGLE_ADAPTIVE_FLOOR:-0.15}
export WIGGLE_ADAPTIVE_WINDOW=${WIGGLE_ADAPTIVE_WINDOW:-8}
export WIGGLE_ADAPTIVE_WARMUP_GROUPS=${WIGGLE_ADAPTIVE_WARMUP_GROUPS:-2}
export WIGGLE_ADAPTIVE_INIT_STATS=${WIGGLE_ADAPTIVE_INIT_STATS:-}

# Wiggle-to-Click env parameters (100% v9.8.5b train-eval identical, real SAM 2.1 + hardware EGL on GPUs 4-7)
# NEVER lower below 8192 (Thinking CoT + JSON action requires full 8192 headroom)
export WIGGLE_MAX_TURN_TOKENS=${WIGGLE_MAX_TURN_TOKENS:-8192}
export WIGGLE_RENDER_SIZE=${WIGGLE_RENDER_SIZE:-512}
export WIGGLE_WRIST_RENDER_SIZE=${WIGGLE_WRIST_RENDER_SIZE:-256}
export WIGGLE_RESPONSE_BUDGET=${WIGGLE_RESPONSE_BUDGET:-$MAX_RESPONSE}
export WIGGLE_SESSION_CAP=${WIGGLE_SESSION_CAP:-96}
export WIGGLE_SAM2_GPUS=${WIGGLE_SAM2_GPUS:-4,5,6,7}
export WIGGLE_TRACKER_TYPE=${WIGGLE_TRACKER_TYPE:-sam2}
export SAM2_CHECKPOINT
export WIGGLE_GROUNDING_MODE=${WIGGLE_GROUNDING_MODE:-frozen_grounder}
export WIGGLE_WILDCAM=${WIGGLE_WILDCAM:-0}
export WIGGLE_CAMERA_KICK=${WIGGLE_CAMERA_KICK:-0}
export WIGGLE_EXTRA_PYTHONPATH=${WIGGLE_EXTRA_PYTHONPATH:-}

# Compute SESSIONS_PER_REPLICA so total standalone replicas * SESSIONS_PER_REPLICA == WIGGLE_SESSION_CAP
TOTAL_ROLLOUT_REPLICAS=$((ROLLOUT_NNODES * ROLLOUT_GPUS_PER_NODE))
DEFAULT_SESSIONS_PER_REPLICA=$(((WIGGLE_SESSION_CAP + TOTAL_ROLLOUT_REPLICAS - 1) / TOTAL_ROLLOUT_REPLICAS))
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-$DEFAULT_SESSIONS_PER_REPLICA}
export WIGGLE_GROUNDER_PROXY_HOST=${WIGGLE_GROUNDER_PROXY_HOST:-auto}
export LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear_wiggle_b300}
export WIGGLE_SAM2_RR_DIR=${WIGGLE_SAM2_RR_DIR:-$LOCAL_DIR}

# Verified 2.06x rollout engine optimizations (CUDAGRAPH_ENC=0 keeps multi-worker SAM 2.1 + EGL 100% crash-free)
export WIGGLE_SKIP_UNUSED_CAM_OBS=${WIGGLE_SKIP_UNUSED_CAM_OBS:-1}
export WIGGLE_SAM2_BF16_CACHE=${WIGGLE_SAM2_BF16_CACHE:-1}
export WIGGLE_SAM2_BATCH_COMPILE_ENC=${WIGGLE_SAM2_BATCH_COMPILE_ENC:-1}
export WIGGLE_SAM2_CUDNN_SDPA=${WIGGLE_SAM2_CUDNN_SDPA:-1}
export WIGGLE_SAM2_BATCH_TRACK=${WIGGLE_SAM2_BATCH_TRACK:-1}
export WIGGLE_REUSE_MUJOCO_ENV=${WIGGLE_REUSE_MUJOCO_ENV:-1}
export WIGGLE_SAM2_CUDAGRAPH_ENC=${WIGGLE_SAM2_CUDAGRAPH_ENC:-0}
export WIGGLE_SAM2_FAST_MEM_ATTN=${WIGGLE_SAM2_FAST_MEM_ATTN:-1}
export WIGGLE_SAM2_FAST_MEM_KV=${WIGGLE_SAM2_FAST_MEM_KV:-1}
export WIGGLE_FAST_MUJOCO_STEP=${WIGGLE_FAST_MUJOCO_STEP:-1}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$LOCAL_DIR/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$LOCAL_DIR/triton}

# Optional checkpoint warm-start & optimizer reset
RESUME_FROM=${RESUME_FROM:-}
RESET_OPTIMIZER=${RESET_OPTIMIZER:-0}

LOGGER=${LOGGER:-'["console","file","tensorboard"]'}
# ---- end user-adjustable ----

MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
# shellcheck source=./qwen3_5_9b.sh
source "$SCRIPT_DIR/qwen3_5_9b.sh"

VERL_SRC=$ROOT/3rdparty/verl/src
planner_transport_patch=$ROOT/3rdparty/verl/patches/0054-preserve-planner-finish-reason.patch
if [ -f "$planner_transport_patch" ] && ! git -C "$VERL_SRC" apply --reverse --check "$planner_transport_patch" 2>/dev/null; then
  # Apply the bridge's registered extension to an isolated, clean staged verl checkout.
  if [ -n "$(git -C "$VERL_SRC" status --porcelain)" ]; then
    echo "Refusing to apply the Planner finish-reason patch to a dirty verl checkout" >&2
    exit 1
  fi
  git -C "$VERL_SRC" apply --check "$planner_transport_patch"
  git -C "$VERL_SRC" -c user.name='Wiggle2Click bridge' -c user.email='wiggle2click@localhost' \
    am --keep-non-patch "$planner_transport_patch"
fi
if [ "$WIGGLE_PLANNER_FORMAT_MODE" = strict ] && [ ! -f "$planner_transport_patch" ]; then
  echo "Strict Planner requires the updated PEAR bridge in the isolated runtime" >&2
  exit 1
fi
RUN_DIR=$(readlink -m "$RUN")
VAL400_ARGS=()
if [[ ${WIGGLE_VAL400:-0} == 1 ]]; then
  grep -q 'wiggle2click.libero_validation' "$ROOT/pear/trainer/trainer.py" ||
    { echo "Install pear-val400.patch before enabling LIBERO monitoring" >&2; exit 1; }
  VAL_EPISODES="$RUN_DIR/val_dumps/libero_val400.json"
  "$VERL_ENV/bin/python" "$WIGGLE2CLICK_ROOT/wiggle2click/libero_validation.py" "$VAL_EPISODES"
  VAL400_ARGS=(
    trainer.val_before_train=True trainer.test_freq=20
    data.validation_shuffle=False data.val_batch_size=400
    actor_rollout_ref.rollout.val_kwargs.n=1 actor_rollout_ref.rollout.val_kwargs.do_sample=False
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 actor_rollout_ref.rollout.val_kwargs.top_p=1.0
    actor_rollout_ref.rollout.val_kwargs.top_k=-1
  )
fi
PEAR_LOG_DIR=$RUN_DIR/sim
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)

mkdir -p -m 700 "$LOCAL_DIR"
export WIGGLE_REPLAY_ENABLE=${WIGGLE_REPLAY_ENABLE:-0}
if [[ "$WIGGLE_REPLAY_ENABLE" = 1 ]]; then
  export WIGGLE_REPLAY_COEF=${WIGGLE_REPLAY_COEF:-0.01}
  export WIGGLE_REPLAY_DATA_ROOT="${WIGGLE_REPLAY_DATA_ROOT:?Set WIGGLE_REPLAY_DATA_ROOT for Planner replay}"
  export WIGGLE_REPLAY_INTERVAL=${WIGGLE_REPLAY_INTERVAL:-1}
  export WIGGLE_REPLAY_GLOBAL_BATCH=${WIGGLE_REPLAY_GLOBAL_BATCH:-16}
  export WIGGLE_REPLAY_MIX=${WIGGLE_REPLAY_MIX:-4,4,4,4}
  export WIGGLE_REPLAY_SEED=${WIGGLE_REPLAY_SEED:-42}
  WIGGLE_REPLAY_ENABLE=$("$VERL_ENV/bin/python" -c 'import sys; print(int(float(sys.argv[1]) != 0))' "$WIGGLE_REPLAY_COEF")
elif [[ "$WIGGLE_REPLAY_ENABLE" != 0 ]]; then
  echo 'WIGGLE_REPLAY_ENABLE must be 0 or 1' >&2
  exit 1
fi
if [[ "$WIGGLE_REPLAY_ENABLE" = 1 ]]; then
  grep -q planner_replay_plan "$ROOT/pear/trainer/engine.py" &&
    grep -q planner_replay_plan "$ROOT/pear/trainer/trainer.py" ||
    { echo "Reinstall the updated pear_stateful_hooks.patch before enabling replay" >&2; exit 1; }
  if [[ ! -f "$WIGGLE_REPLAY_DATA_ROOT/planner_sft.jsonl" ]]; then
    replay_dir=$(mktemp -d "$LOCAL_DIR/planner-replay.XXXXXXXX")
    "$VERL_ENV/bin/python" "$WIGGLE2CLICK_ROOT/scripts/prepare_planner_replay.py" "$WIGGLE_REPLAY_DATA_ROOT" "$replay_dir"
    export WIGGLE_REPLAY_DATA_ROOT="$replay_dir"
  fi
fi
mkdir -p "$RUN_DIR" "$PEAR_LOG_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
# Reset local & legacy round-robin counters so SAM2/EGL workers split evenly across WIGGLE_SAM2_GPUS
rm -f "$PEAR_LOG_DIR/.sam2_gpu_rr" "$WIGGLE_SAM2_RR_DIR"/.wiggle_sam2_gpu_rr_* 2>/dev/null || true

export RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
export RAY_local_fs_capacity_threshold=${RAY_local_fs_capacity_threshold:-0.99}
if [ -f "$ROOT/scripts/gpu_process_variables.sh" ]; then
  # shellcheck source=/dev/null
  source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
fi
CUDA_COMPAT_DIR=${CUDA_COMPAT_DIR:-$WORK_DIR/cuda-compat-13-0/usr/local/cuda-13.0/compat}
if [ -d "$CUDA_COMPAT_DIR" ]; then
  export LD_LIBRARY_PATH="$CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Auto-start (or restart) single-node 8-GPU Ray head when AUTO_START_RAY=1
RAY_BIN=$VERL_ENV/bin/ray
if [ "$RESTART_RAY" = "1" ]; then
  echo "[run_8xb300] RESTART_RAY=1: stopping any existing Ray cluster..."
  "$RAY_BIN" stop --force >/dev/null 2>&1 || true
  sleep 2
fi
if [ "$AUTO_START_RAY" = "1" ]; then
  if ! "$RAY_BIN" status >/dev/null 2>&1; then
    echo "[run_8xb300] Ray not running; bootstrapping 8-GPU Ray head via start_ray_8xb300.sh..."
    RAY_DETACH=1 \
    PEAR_ROOT="$ROOT" \
    WORK_DIR="$WORK_DIR" \
    MODEL="$MODEL" \
    VERL_ENV="$VERL_ENV" \
    LOCAL_DIR="$LOCAL_DIR" \
    RAY_GPUS="$RAY_GPUS" \
    TRAINER_SLOTS="$TRAINER_GPUS_PER_NODE" \
    ROLLOUT_SLOTS="$ROLLOUT_GPUS_PER_NODE" \
    WIGGLE_SERVERS="$WIGGLE_SESSION_CAP" \
    LIBERO_SERVERS="$WIGGLE_SESSION_CAP" \
    START_GROUNDER="$START_GROUNDER" \
      bash "$SCRIPT_DIR/start_ray_8xb300.sh"
    for _ in $(seq 1 30); do
      if "$RAY_BIN" status >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
    "$RAY_BIN" status
  fi
fi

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
  actor_rollout_ref.rollout.temperature="$ROLLOUT_TEMP"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
)

ACTOR_ARGS=(
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH"
  actor_rollout_ref.actor.optim.lr="$ACTOR_LR"
  actor_rollout_ref.actor.entropy_coeff="$ACTOR_ENTROPY_COEFF"
  actor_rollout_ref.actor.use_kl_loss="$ACTOR_USE_KL_LOSS"
  actor_rollout_ref.actor.kl_loss_coef="$ACTOR_KL_LOSS_COEFF"
  actor_rollout_ref.actor.kl_loss_type="$ACTOR_KL_LOSS_TYPE"
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
  actor_rollout_ref.actor.entropy_checkpointing=True
)

TRAINER_ARGS=(
  run_dir="$RUN_DIR"
  trainer.n_gpus_per_node="$TRAINER_GPUS_PER_NODE"
  trainer.nnodes="$TRAINER_NNODES"
  trainer.validation_data_dir="$RUN_DIR/val_dumps"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  trainer.save_freq="$SAVE_FREQ"
  trainer.max_actor_ckpt_to_keep="$MAX_ACTOR_CKPT_TO_KEEP"
  trainer.logger="$LOGGER"
  trainer.experiment_name="$(basename "$RUN_DIR")"
  trainer.default_local_dir="$RUN_DIR/ckpt"
  hydra.run.dir="$RUN_DIR/hydra/$START_TIME"
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA"
)

HYBRID_ARGS=()
if [ "$HYBRID_ENGINE" = "1" ]; then
  HYBRID_ARGS=(
    actor_rollout_ref.hybrid_engine=True
    trainer.v1.separate_async.hybrid_rollout.enable_switch=True
    actor_rollout_ref.rollout.enable_sleep_mode=True
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.gpu_memory_utilization="$HYBRID_GPU_MEM_UTIL"
  )
else
  HYBRID_ARGS=(
    actor_rollout_ref.hybrid_engine=False
  )
fi

RESUME_ARGS=()
if [ -n "$RESUME_FROM" ]; then
  RESUME_ARGS=(
    trainer.resume_mode=resume_path
    trainer.resume_from_path="$RESUME_FROM"
  )
  if [ "$RESET_OPTIMIZER" = "1" ]; then
    RESUME_ARGS+=("actor_rollout_ref.actor.checkpoint.load_contents=[model]")
  fi
fi

ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
EXTERNAL_MODULES=pear.rollout.server,$MODEL_MODULES
RAY_ARGS=(
  "$ENV_VAR.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  "$ENV_VAR.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC:$WIGGLE2CLICK_ROOT'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH='$RUN_DIR/metrics_$START_TIME.jsonl'"
  "$ENV_VAR.LIBERO_CONFIG_PATH='$LIBERO_CONFIG_PATH'"
  "$ENV_VAR.LIBERO_PYTHON='$LIBERO_PYTHON'"
  "$ENV_VAR.WIGGLE2CLICK_ROOT='$WIGGLE2CLICK_ROOT'"
  "$ENV_VAR.WIGGLE_GROUNDER_URL='$WIGGLE_GROUNDER_URL'"
  "$ENV_VAR.WIGGLE_GROUNDER_PROXY_HOST='$WIGGLE_GROUNDER_PROXY_HOST'"
  "$ENV_VAR.WIGGLE_SAM2_RR_DIR='$WIGGLE_SAM2_RR_DIR'"
  "$ENV_VAR.WIGGLE_GROUNDER_MODEL='$WIGGLE_GROUNDER_MODEL'"
  "$ENV_VAR.WIGGLE_GROUNDER_TEMPERATURE='$WIGGLE_GROUNDER_TEMPERATURE'"
  "$ENV_VAR.WIGGLE_GROUNDER_FORMAT='$WIGGLE_GROUNDER_FORMAT'"
  "$ENV_VAR.WIGGLE_PURE_AIR_AVOIDANCE='$WIGGLE_PURE_AIR_AVOIDANCE'"
  "$ENV_VAR.WIGGLE_SHAPED_SUCCESS_REWARD='$WIGGLE_SHAPED_SUCCESS_REWARD'"
  "$ENV_VAR.WIGGLE_JOINT_GROUNDER='$WIGGLE_JOINT_GROUNDER'"
  "$ENV_VAR.WIGGLE_STATELESS_PLANNER='$WIGGLE_STATELESS_PLANNER'"
  "$ENV_VAR.WIGGLE_PLANNER_FORMAT_MODE='$WIGGLE_PLANNER_FORMAT_MODE'"
  "$ENV_VAR.WIGGLE_PLANNER_FORMAT_PENALTY='$WIGGLE_PLANNER_FORMAT_PENALTY'"
  "$ENV_VAR.WIGGLE_GROUNDER_ADV_SCALE='$WIGGLE_GROUNDER_ADV_SCALE'"
  "$ENV_VAR.WIGGLE_MAX_GROUNDER_SUBTRAJS='$WIGGLE_MAX_GROUNDER_SUBTRAJS'"
  "$ENV_VAR.WIGGLE_DISABLE_EPIPOLAR_OVERLAY='$WIGGLE_DISABLE_EPIPOLAR_OVERLAY'"
  "$ENV_VAR.WIGGLE_GROUNDER_EPI_GATING='$WIGGLE_GROUNDER_EPI_GATING'"
  "$ENV_VAR.WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE='$WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE'"
  "$ENV_VAR.WIGGLE_GROUNDER_EPI_PENALTY='$WIGGLE_GROUNDER_EPI_PENALTY'"
  "$ENV_VAR.WIGGLE_GROUNDER_PARSE_PENALTY='$WIGGLE_GROUNDER_PARSE_PENALTY'"
  "$ENV_VAR.WIGGLE_GROUNDER_EPI_TAU='$WIGGLE_GROUNDER_EPI_TAU'"
  "$ENV_VAR.WIGGLE_GROUNDER_ADV_MEAN_CAP='$WIGGLE_GROUNDER_ADV_MEAN_CAP'"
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
  "$ENV_VAR.TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1'"
  "$ENV_VAR.NO_PROXY='127.0.0.1,localhost'"
)
RAY_ARGS+=("$ENV_VAR.WIGGLE_REPLAY_ENABLE='$WIGGLE_REPLAY_ENABLE'")
if [[ "$WIGGLE_REPLAY_ENABLE" = 1 ]]; then
  for key in DATA_ROOT INTERVAL GLOBAL_BATCH MIX COEF SEED; do
    name="WIGGLE_REPLAY_$key"
    RAY_ARGS+=("$ENV_VAR.$name='${!name}'")
  done
fi
if [ -d "$CUDA_COMPAT_DIR" ]; then
  RAY_ARGS+=("$ENV_VAR.LD_LIBRARY_PATH='$LD_LIBRARY_PATH'")
fi
for _net_var in NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE NCCL_IB_HCA NCCL_DEBUG WIGGLE_GROUNDER_PROXY_ADVERTISE_HOST; do
  if [ -n "${!_net_var:-}" ]; then
    RAY_ARGS+=("$ENV_VAR.${_net_var}='${!_net_var}'")
  fi
done

export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export PEAR_LOG_DIR
export WANDB_DIR=$RUN_DIR
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC:$WIGGLE2CLICK_ROOT${PYTHONPATH:+:$PYTHONPATH}

echo "[run_8xb300] Launching Wiggle-to-Click x PEAR on 8xB300 profile ($GPU)" | tee -a "$RUN_DIR/train.log"
echo "[run_8xb300]   planner_format=${WIGGLE_PLANNER_FORMAT_MODE} planner_format_penalty=${WIGGLE_PLANNER_FORMAT_PENALTY}" | tee -a "$RUN_DIR/train.log"
echo "[run_8xb300]   hybrid=${HYBRID_ENGINE} joint_grounder=${WIGGLE_JOINT_GROUNDER} stateless_planner=${WIGGLE_STATELESS_PLANNER} adaptive_sampling=${WIGGLE_ADAPTIVE_SAMPLING} pure_air=${WIGGLE_PURE_AIR_AVOIDANCE} max_turns=${WIGGLE_MAX_TURNS} temp=${ROLLOUT_TEMP}/${WIGGLE_GROUNDER_TEMPERATURE} batch=${BATCH} n=${N} lr=${ACTOR_LR} session_cap=${WIGGLE_SESSION_CAP} sam2_gpus=${WIGGLE_SAM2_GPUS}" | tee -a "$RUN_DIR/train.log"

bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check | tee -a "$RUN_DIR/train.log"

"$VERL_ENV/bin/python" -m pear.monitor.progress_panel \
  --target $((BATCH * N)) \
  --group "$N" \
  --run "$RUN_DIR" \
  --json \
  >> "$RUN_DIR/progress.log" 2>&1 &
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
  "${VAL400_ARGS[@]}" \
  "${HYBRID_ARGS[@]}" \
  "${RESUME_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN_DIR/train.log"
