#!/usr/bin/env bash
# Unified single-command 8xB300 (288 GB HBM3e/GPU) cluster pipeline:
#   Stage 0: Verify/auto-download 6-bucket Robot+CoTrain SFT dataset & refresh latest PEAR hooks patch
#   Stage 1: Full-Pool (100% of all 6 buckets = 42,243 samples/ep) Full-Parameter SFT on 8xB300
#            (2 epochs, saving standalone bf16 HF checkpoints every 0.5 epoch:
#             epoch_0.5, epoch_1.0, epoch_1.5, epoch_2.0)
#   Stage 2: Latest Step-125-fixed Phase B.1 Pure-Air Joint Planner+Grounder RL on 8xB300
#            starting directly from SFT `epoch_2.0` for 300 steps (all 4 LIBERO suites / 40 tasks)
#
# Usage (cluster one-command launch):
#   PEAR_ROOT=/data/pear \
#   WORK_DIR=/data/pear_work \
#   BASE_MODEL=/data/checkpoints/Qwen3.5-9B \
#   DATA_ROOT=/data/datasets \
#   LIBERO_PYTHON=/data/envs/libero/bin/python \
#   SAM2_CHECKPOINT=/data/weights/sam2.1_hiera_large.pt \
#   RUN_ROOT=/data/pear_work/runs/wiggle_full_sft_2ep_then_rl_300 \
#     bash pear_bridge/recipes/run_sft_then_rl_8xb300.sh
set -euo pipefail

SCRIPT_DIR=$(cd -P "$(dirname "$0")" && pwd -P)
WIGGLE2CLICK_ROOT=${WIGGLE2CLICK_ROOT:-$(cd -P "$SCRIPT_DIR/../.." && pwd -P)}

if [ -z "${PEAR_ROOT:-}" ]; then
  CAND_ROOT=$(cd -L "$(dirname "$0")/../../.." && pwd -P)
  if [ -d "$CAND_ROOT/pear" ]; then
    PEAR_ROOT=$CAND_ROOT
  else
    echo "[sft_then_rl] ERROR: set PEAR_ROOT to your mit-han-lab/pear checkout." >&2
    exit 1
  fi
fi

# ---- Core paths ----
WORK_DIR=${WORK_DIR:?set WORK_DIR (PEAR work dir containing envs/verl)}
BASE_MODEL=${BASE_MODEL:-${MODEL:?set BASE_MODEL (or MODEL) to base Qwen3.5-9B HF directory}}
RUN_ROOT=${RUN_ROOT:-${RUN:?set RUN_ROOT (or RUN) to pipeline output directory}}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
SFT_ENV=${SFT_ENV:-$VERL_ENV}
LIBERO_PYTHON=${LIBERO_PYTHON:-$WORK_DIR/envs/libero/bin/python}
LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-${HOME:-/tmp}/.libero}
SAM2_CHECKPOINT=${SAM2_CHECKPOINT:-$WIGGLE2CLICK_ROOT/weights/sam2.1_hiera_large.pt}

# ---- Dataset paths (auto-downloadable from public ModelScope repo if missing) ----
DATA_ROOT=${DATA_ROOT:-$WORK_DIR/datasets}
ROBOT_DATASET_DIR=${ROBOT_DATASET_DIR:-$DATA_ROOT/wiggle_pure_air_sft_merged_1400}
GENERAL_DATASET_DIR=${GENERAL_DATASET_DIR:-$DATA_ROOT/wiggle_general_cotrain_v1}
AUTO_DOWNLOAD_DATA=${AUTO_DOWNLOAD_DATA:-1}
MS_REPO_ID=${MS_REPO_ID:-BnyangZzz/wiggle-pure-air-sft-1400-cotrain-v1}
BUNDLE_DIR=${BUNDLE_DIR:-$DATA_ROOT/_bundle_wiggle_sft_1400}

# ---- Stage 0 options ----
INSTALL_BRIDGE=${INSTALL_BRIDGE:-1}
REFRESH_PATCH=${REFRESH_PATCH:-1}

# ---- Stage 1: Full-Pool Full-Parameter SFT hyperparameters (8xB300) ----
SFT_OUT_DIR=${SFT_OUT_DIR:-$RUN_ROOT/sft_full_a3_2ep}
SFT_GPUS=${SFT_GPUS:-0,1,2,3,4,5,6,7}
IFS=',' read -r -a _SFT_GPU_ARR <<< "$SFT_GPUS"
SFT_NPROC=${SFT_NPROC:-${#_SFT_GPU_ARR[@]}}
SFT_TRAIN_MODE=${SFT_TRAIN_MODE:-full}
SFT_ABLATION=${SFT_ABLATION:-A3}
SFT_USE_ALL_POOL=${SFT_USE_ALL_POOL:-1}
SFT_EPOCHS=${SFT_EPOCHS:-2}
SFT_SAVE_EVERY_EPOCHS=${SFT_SAVE_EVERY_EPOCHS:-0.5}
SFT_LR=${SFT_LR:-1e-5}
SFT_WEIGHT_DECAY=${SFT_WEIGHT_DECAY:-0.01}
SFT_WARMUP_RATIO=${SFT_WARMUP_RATIO:-0.05}
SFT_MAX_GRAD_NORM=${SFT_MAX_GRAD_NORM:-1.0}
SFT_GRAD_ACCUM=${SFT_GRAD_ACCUM:-8}
SFT_MAX_LENGTH=${SFT_MAX_LENGTH:-4096}
SFT_NUM_WORKERS=${SFT_NUM_WORKERS:-4}
SFT_ATTN_IMPL=${SFT_ATTN_IMPL:-sdpa}
SFT_GRAD_CKPT_FLAG=${SFT_GRAD_CKPT_FLAG:---no-grad-ckpt}
SFT_MASTER_PORT=${SFT_MASTER_PORT:-29541}
SFT_LOG_EVERY=${SFT_LOG_EVERY:-20}
SFT_SEED=${SFT_SEED:-42}
SKIP_SFT_IF_DONE=${SKIP_SFT_IF_DONE:-1}
SFT_DRY_RUN=${SFT_DRY_RUN:-0}

# ---- Stage 2: Latest Fixed Phase B.1 Pure-Air RL hyperparameters (8xB300, 300 steps) ----
RUN_RL=${RUN_RL:-1}
RL_INIT_TAG=${RL_INIT_TAG:-epoch_${SFT_EPOCHS}.0}
RL_INIT_MODEL=${RL_INIT_MODEL:-$SFT_OUT_DIR/$RL_INIT_TAG}
RL_RUN_DIR=${RL_RUN_DIR:-$RUN_ROOT/rl_phase_b1_from_${RL_INIT_TAG}_300steps}
RL_STEPS=${RL_STEPS:-300}
RL_EPISODES=${RL_EPISODES:-$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_4suite_all.json}
RL_VAL_EPISODES=${RL_VAL_EPISODES:-$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_goal_val.json}
RL_BATCH=${RL_BATCH:-32}
RL_N=${RL_N:-8}
RL_SAVE_FREQ=${RL_SAVE_FREQ:-10}
RL_MAX_ACTOR_CKPT_TO_KEEP=${RL_MAX_ACTOR_CKPT_TO_KEEP:-2}
RL_ACTOR_LR=${RL_ACTOR_LR:-2e-6}
RL_ACTOR_ENTROPY_COEFF=${RL_ACTOR_ENTROPY_COEFF:-0.0}
RL_ACTOR_USE_KL_LOSS=${RL_ACTOR_USE_KL_LOSS:-True}
RL_ACTOR_KL_LOSS_COEFF=${RL_ACTOR_KL_LOSS_COEFF:-0.002}
RL_ACTOR_KL_LOSS_TYPE=${RL_ACTOR_KL_LOSS_TYPE:-low_var_kl}
# Pure-Air & single-turn train-eval parity (matches 1,400-ep single-turn Pure-Air SFT & 24-turn LIBERO eval!)
WIGGLE_PURE_AIR_AVOIDANCE=${WIGGLE_PURE_AIR_AVOIDANCE:-1}
WIGGLE_SHAPED_SUCCESS_REWARD=${WIGGLE_SHAPED_SUCCESS_REWARD:-1}
WIGGLE_STATELESS_PLANNER=${WIGGLE_STATELESS_PLANNER:-1}
WIGGLE_ADAPTIVE_SAMPLING=${WIGGLE_ADAPTIVE_SAMPLING:-0}
WIGGLE_MAX_TURNS=${WIGGLE_MAX_TURNS:-24}
ROLLOUT_TEMP=${ROLLOUT_TEMP:-1.0}
# Latest Step-125-fixed Joint Planner + Grounder GRPO defaults
WIGGLE_JOINT_GROUNDER=${WIGGLE_JOINT_GROUNDER:-1}
WIGGLE_GROUNDER_FORMAT=${WIGGLE_GROUNDER_FORMAT:-hybrid}
WIGGLE_GROUNDER_TEMPERATURE=${WIGGLE_GROUNDER_TEMPERATURE:-$ROLLOUT_TEMP}
WIGGLE_GROUNDER_EPI_GATING=${WIGGLE_GROUNDER_EPI_GATING:-1}
WIGGLE_GROUNDER_PARSE_PENALTY=${WIGGLE_GROUNDER_PARSE_PENALTY:-1.0}
WIGGLE_GROUNDER_ADV_MEAN_CAP=${WIGGLE_GROUNDER_ADV_MEAN_CAP:-0.0}

mkdir -p "$RUN_ROOT" "$SFT_OUT_DIR" "$RL_RUN_DIR"
PIPELINE_LOG="$RUN_ROOT/pipeline.log"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)][sft_then_rl] $*" | tee -a "$PIPELINE_LOG"
}

check_dataset_ready() {
  local required=(
    "$ROBOT_DATASET_DIR/planner_sft.jsonl"
    "$ROBOT_DATASET_DIR/grounder_sft.jsonl"
    "$GENERAL_DATASET_DIR/bucket_nat_grounding.jsonl"
    "$GENERAL_DATASET_DIR/bucket_cua_grounding.jsonl"
    "$GENERAL_DATASET_DIR/bucket_cua_traj.jsonl"
    "$GENERAL_DATASET_DIR/bucket_vqa_distill.jsonl"
  )
  for f in "${required[@]}"; do
    if [ ! -s "$f" ]; then
      return 1
    fi
  done
  return 0
}

log "========================================================================"
log "Wiggle-to-Click Unified 8xB300 Pipeline: Full-Pool Full-Param SFT -> RL"
log "  WIGGLE2CLICK_ROOT   = $WIGGLE2CLICK_ROOT"
log "  PEAR_ROOT           = $PEAR_ROOT"
log "  WORK_DIR            = $WORK_DIR"
log "  BASE_MODEL          = $BASE_MODEL"
log "  ROBOT_DATASET_DIR   = $ROBOT_DATASET_DIR"
log "  GENERAL_DATASET_DIR = $GENERAL_DATASET_DIR"
log "  SFT_OUT_DIR         = $SFT_OUT_DIR (mode=$SFT_TRAIN_MODE, epochs=$SFT_EPOCHS, save_every=$SFT_SAVE_EVERY_EPOCHS, use_all_pool=$SFT_USE_ALL_POOL)"
log "  RL_INIT_MODEL       = $RL_INIT_MODEL"
log "  RL_RUN_DIR          = $RL_RUN_DIR (steps=$RL_STEPS, episodes=$RL_EPISODES)"
log "========================================================================"

if command -v df >/dev/null 2>&1; then
  log "Disk space at RUN_ROOT:"
  df -h "$RUN_ROOT" | tee -a "$PIPELINE_LOG"
fi

# ---- Stage 0A: Verify or auto-download SFT dataset ----
if ! check_dataset_ready; then
  if [ "$AUTO_DOWNLOAD_DATA" = "1" ]; then
    log "SFT dataset incomplete under DATA_ROOT=$DATA_ROOT; downloading public ModelScope repo $MS_REPO_ID..."
    mkdir -p "$DATA_ROOT" "$BUNDLE_DIR"
    if command -v modelscope >/dev/null 2>&1; then
      modelscope download --dataset "$MS_REPO_ID" --local_dir "$BUNDLE_DIR" 2>&1 | tee -a "$PIPELINE_LOG"
    elif [ -x "$SFT_ENV/bin/modelscope" ]; then
      "$SFT_ENV/bin/modelscope" download --dataset "$MS_REPO_ID" --local_dir "$BUNDLE_DIR" 2>&1 | tee -a "$PIPELINE_LOG"
    elif [ -x "$SFT_ENV/bin/python" ] && "$SFT_ENV/bin/python" -c "import modelscope" >/dev/null 2>&1; then
      "$SFT_ENV/bin/python" -c "from modelscope.hub.snapshot_download import snapshot_download; snapshot_download('$MS_REPO_ID', repo_type='dataset', local_dir='$BUNDLE_DIR')" 2>&1 | tee -a "$PIPELINE_LOG"
    elif command -v python3 >/dev/null 2>&1 && python3 -c "import modelscope" >/dev/null 2>&1; then
      python3 -c "from modelscope.hub.snapshot_download import snapshot_download; snapshot_download('$MS_REPO_ID', repo_type='dataset', local_dir='$BUNDLE_DIR')" 2>&1 | tee -a "$PIPELINE_LOG"
    else
      log "ERROR: Dataset missing and 'modelscope' CLI/package not found. Install via 'pip install modelscope' or pre-unpack dataset into $DATA_ROOT."
      exit 1
    fi
    log "Unpacking & verifying SHA256 + 0-missing-image audit into $DATA_ROOT..."
    (cd "$BUNDLE_DIR" && bash unpack.sh "$DATA_ROOT") 2>&1 | tee -a "$PIPELINE_LOG"
  fi
fi

if ! check_dataset_ready; then
  log "ERROR: Required 6-bucket SFT JSONLs still missing under ROBOT_DATASET_DIR=$ROBOT_DATASET_DIR and GENERAL_DATASET_DIR=$GENERAL_DATASET_DIR"
  exit 1
fi
log "Stage 0A OK: All 6 SFT bucket JSONLs verified."

# ---- Stage 0B: Refresh PEAR bridge (ensures latest Step-125-fixed patch & editable wiggle2click) ----
if [ "$INSTALL_BRIDGE" = "1" ] && [ "$SFT_DRY_RUN" != "1" ]; then
  log "Stage 0B: Installing/refreshing PEAR bridge (REFRESH_PATCH=$REFRESH_PATCH)..."
  REFRESH_PATCH="$REFRESH_PATCH" bash "$WIGGLE2CLICK_ROOT/scripts/install_pear_bridge.sh" \
    "$PEAR_ROOT" "$WORK_DIR" "$LIBERO_PYTHON" 2>&1 | tee -a "$PIPELINE_LOG"
fi

# ---- Stage 1: Full-Pool Full-Parameter SFT (2 epochs, save every 0.5 epoch) ----
SFT_CMD_EXTRA=()
if [ "$SFT_USE_ALL_POOL" = "1" ]; then
  SFT_CMD_EXTRA+=(--use-all-pool)
fi
if [ -n "$SFT_GRAD_CKPT_FLAG" ]; then
  # shellcheck disable=SC2206
  SFT_CMD_EXTRA+=($SFT_GRAD_CKPT_FLAG)
fi

if [ "$SFT_DRY_RUN" = "1" ]; then
  log "Stage 1 [DRY-RUN]: Computing exact schedule & checkpoint plan..."
  "$SFT_ENV/bin/python" "$WIGGLE2CLICK_ROOT/scripts/train_multisource_sft.py" \
    --train-mode "$SFT_TRAIN_MODE" \
    --ablation "$SFT_ABLATION" \
    --robot-dataset-dir "$ROBOT_DATASET_DIR" \
    --general-dataset-dir "$GENERAL_DATASET_DIR" \
    --base-model "$BASE_MODEL" \
    --out-dir "$SFT_OUT_DIR" \
    --epochs "$SFT_EPOCHS" \
    --save-every-epochs "$SFT_SAVE_EVERY_EPOCHS" \
    --lr "$SFT_LR" \
    --weight-decay "$SFT_WEIGHT_DECAY" \
    --warmup-ratio "$SFT_WARMUP_RATIO" \
    --max-grad-norm "$SFT_MAX_GRAD_NORM" \
    --grad-accum "$SFT_GRAD_ACCUM" \
    --max-length "$SFT_MAX_LENGTH" \
    --attn-impl "$SFT_ATTN_IMPL" \
    --seed "$SFT_SEED" \
    --dry-run \
    --dry-run-world-size "$SFT_NPROC" \
    "${SFT_CMD_EXTRA[@]}" 2>&1 | tee -a "$PIPELINE_LOG"
  exit 0
fi

if [ "$SKIP_SFT_IF_DONE" = "1" ] && [ -f "$RL_INIT_MODEL/SFT_DONE.txt" ] && [ -f "$RL_INIT_MODEL/config.json" ]; then
  log "Stage 1 SKIPPED: Completed SFT checkpoint already exists at $RL_INIT_MODEL (SFT_DONE.txt found)."
else
  # Release any stale Ray processes so all 8 GPUs are 100% free for Full-Param SFT
  if [ -x "$VERL_ENV/bin/ray" ]; then
    log "Stopping any existing Ray cluster before 8-GPU Full-Param SFT..."
    "$VERL_ENV/bin/ray" stop --force >/dev/null 2>&1 || true
    sleep 3
  fi

  if [ -f "$PEAR_ROOT/scripts/gpu_process_variables.sh" ]; then
    # shellcheck source=/dev/null
    source "$PEAR_ROOT/scripts/gpu_process_variables.sh" "$SFT_ENV"
  fi
  CUDA_COMPAT_DIR=${CUDA_COMPAT_DIR:-$WORK_DIR/cuda-compat-13-0/usr/local/cuda-13.0/compat}
  if [ -d "$CUDA_COMPAT_DIR" ]; then
    export LD_LIBRARY_PATH="$CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi

  TORCHRUN_BIN="$SFT_ENV/bin/torchrun"
  if [ ! -x "$TORCHRUN_BIN" ]; then
    log "ERROR: torchrun not found at $TORCHRUN_BIN (check SFT_ENV / VERL_ENV)."
    exit 1
  fi

  log "Stage 1 START: Launching ${SFT_NPROC}-GPU Full-Pool Full-Param SFT (GPUs=$SFT_GPUS, lr=$SFT_LR, grad_accum=$SFT_GRAD_ACCUM, eff_bs=$((SFT_NPROC * SFT_GRAD_ACCUM)))..."
  CUDA_VISIBLE_DEVICES="$SFT_GPUS" \
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  TOKENIZERS_PARALLELISM=false \
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
  "$TORCHRUN_BIN" \
    --nproc_per_node="$SFT_NPROC" \
    --master_port="$SFT_MASTER_PORT" \
    "$WIGGLE2CLICK_ROOT/scripts/train_multisource_sft.py" \
    --train-mode "$SFT_TRAIN_MODE" \
    --ablation "$SFT_ABLATION" \
    --robot-dataset-dir "$ROBOT_DATASET_DIR" \
    --general-dataset-dir "$GENERAL_DATASET_DIR" \
    --base-model "$BASE_MODEL" \
    --out-dir "$SFT_OUT_DIR" \
    --epochs "$SFT_EPOCHS" \
    --save-every-epochs "$SFT_SAVE_EVERY_EPOCHS" \
    --lr "$SFT_LR" \
    --weight-decay "$SFT_WEIGHT_DECAY" \
    --warmup-ratio "$SFT_WARMUP_RATIO" \
    --max-grad-norm "$SFT_MAX_GRAD_NORM" \
    --grad-accum "$SFT_GRAD_ACCUM" \
    --max-length "$SFT_MAX_LENGTH" \
    --num-workers "$SFT_NUM_WORKERS" \
    --attn-impl "$SFT_ATTN_IMPL" \
    --log-every "$SFT_LOG_EVERY" \
    --seed "$SFT_SEED" \
    "${SFT_CMD_EXTRA[@]}" 2>&1 | tee -a "$RUN_ROOT/sft.log"

  log "Stage 1 COMPLETE. Saved SFT checkpoints under $SFT_OUT_DIR:"
  ls -ld "$SFT_OUT_DIR"/epoch_* 2>&1 | tee -a "$PIPELINE_LOG" || true
  sleep 5
fi

# Verify RL init checkpoint is a valid standalone HF directory before handing off to Stage 2
if [ ! -f "$RL_INIT_MODEL/config.json" ] || ! ls "$RL_INIT_MODEL"/*.safetensors >/dev/null 2>&1; then
  log "ERROR: RL init checkpoint '$RL_INIT_MODEL' is missing config.json or *.safetensors!"
  exit 1
fi
log "Verified standalone HF checkpoint for RL: $RL_INIT_MODEL"

if [ "$RUN_RL" != "1" ]; then
  log "RUN_RL=$RUN_RL -> stopping cleanly after Stage 1 SFT."
  exit 0
fi

# ---- Stage 2: Latest Fixed Phase B.1 Pure-Air RL on 8xB300 (300 steps from epoch_2.0) ----
log "Stage 2 START: Launching 8xB300 Phase B.1 Pure-Air Joint GRPO from $RL_INIT_MODEL for $RL_STEPS steps..."
log "  EPISODES=$RL_EPISODES | BATCH=$RL_BATCH N=$RL_N LR=$RL_ACTOR_LR"
log "  PURE_AIR=$WIGGLE_PURE_AIR_AVOIDANCE SHAPED_REWARD=$WIGGLE_SHAPED_SUCCESS_REWARD STATELESS_PLANNER=$WIGGLE_STATELESS_PLANNER ADAPTIVE_SAMPLING=$WIGGLE_ADAPTIVE_SAMPLING MAX_TURNS=$WIGGLE_MAX_TURNS ROLLOUT_TEMP=$ROLLOUT_TEMP"
log "  ENTROPY=$RL_ACTOR_ENTROPY_COEFF KL=$RL_ACTOR_USE_KL_LOSS($RL_ACTOR_KL_LOSS_COEFF/$RL_ACTOR_KL_LOSS_TYPE)"
log "  GROUNDER: joint=$WIGGLE_JOINT_GROUNDER fmt=$WIGGLE_GROUNDER_FORMAT T=$WIGGLE_GROUNDER_TEMPERATURE epi=$WIGGLE_GROUNDER_EPI_GATING parse_pen=$WIGGLE_GROUNDER_PARSE_PENALTY adv_cap=$WIGGLE_GROUNDER_ADV_MEAN_CAP"

PEAR_ROOT="$PEAR_ROOT" \
WORK_DIR="$WORK_DIR" \
VERL_ENV="$VERL_ENV" \
WIGGLE2CLICK_ROOT="$WIGGLE2CLICK_ROOT" \
LIBERO_PYTHON="$LIBERO_PYTHON" \
LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH" \
SAM2_CHECKPOINT="$SAM2_CHECKPOINT" \
MODEL="$RL_INIT_MODEL" \
RUN="$RL_RUN_DIR" \
STEPS="$RL_STEPS" \
EPISODES="$RL_EPISODES" \
VAL_EPISODES="$RL_VAL_EPISODES" \
BATCH="$RL_BATCH" \
N="$RL_N" \
SAVE_FREQ="$RL_SAVE_FREQ" \
MAX_ACTOR_CKPT_TO_KEEP="$RL_MAX_ACTOR_CKPT_TO_KEEP" \
ACTOR_LR="$RL_ACTOR_LR" \
ACTOR_ENTROPY_COEFF="$RL_ACTOR_ENTROPY_COEFF" \
ACTOR_USE_KL_LOSS="$RL_ACTOR_USE_KL_LOSS" \
ACTOR_KL_LOSS_COEFF="$RL_ACTOR_KL_LOSS_COEFF" \
ACTOR_KL_LOSS_TYPE="$RL_ACTOR_KL_LOSS_TYPE" \
WIGGLE_PURE_AIR_AVOIDANCE="$WIGGLE_PURE_AIR_AVOIDANCE" \
WIGGLE_SHAPED_SUCCESS_REWARD="$WIGGLE_SHAPED_SUCCESS_REWARD" \
WIGGLE_STATELESS_PLANNER="$WIGGLE_STATELESS_PLANNER" \
WIGGLE_ADAPTIVE_SAMPLING="$WIGGLE_ADAPTIVE_SAMPLING" \
WIGGLE_MAX_TURNS="$WIGGLE_MAX_TURNS" \
ROLLOUT_TEMP="$ROLLOUT_TEMP" \
WIGGLE_JOINT_GROUNDER="$WIGGLE_JOINT_GROUNDER" \
WIGGLE_GROUNDER_FORMAT="$WIGGLE_GROUNDER_FORMAT" \
WIGGLE_GROUNDER_TEMPERATURE="$WIGGLE_GROUNDER_TEMPERATURE" \
WIGGLE_GROUNDER_EPI_GATING="$WIGGLE_GROUNDER_EPI_GATING" \
WIGGLE_GROUNDER_PARSE_PENALTY="$WIGGLE_GROUNDER_PARSE_PENALTY" \
WIGGLE_GROUNDER_ADV_MEAN_CAP="$WIGGLE_GROUNDER_ADV_MEAN_CAP" \
AUTO_START_RAY=1 \
RESTART_RAY=1 \
  bash "$SCRIPT_DIR/run_8xb300.sh" "$@"

log "========================================================================"
log "Pipeline COMPLETE! SFT checkpoints: $SFT_OUT_DIR | RL run: $RL_RUN_DIR"
log "========================================================================"
