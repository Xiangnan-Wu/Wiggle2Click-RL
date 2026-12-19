#!/usr/bin/env bash
# Turnkey 8xB300 Full LIBERO 4-Suite Benchmark Evaluator (Pure-Air & Standard)
#
# Evaluates ONE or MULTIPLE checkpoints (standalone HF dirs from SFT `epoch_0.5..2.0`, base Qwen3.5-9B,
# OR PEAR RL FSDP2 `global_step_K` checkpoints with automatic `verl.model_merger` HF export) across ALL
# 4 LIBERO suites (libero_spatial, libero_object, libero_goal, libero_10) x 10 tasks x 50 official trials
# = 2,000 episodes Full LIBERO benchmark (set N_TRIALS=25 for fast 1,000-episode protocol).
#
# High-speed 8xB300 topology (no GPU model name assertion; scales automatically to EVAL_GPUS):
#   - 1x TP=1 vLLM server per GPU (8 servers on GPUs 0-7, ports 18200..18207, 0.42 util ~= 121 GB/GPU)
#   - 10x persistent real SAM 2.1 + hardware MuJoCo EGL workers per GPU (80 workers total ~= 35 GB/GPU)
#   - Atomic POSIX flock resume-safe queue + live BENCHMARK_REPORT.md + cross-ckpt LIBERO_FULL_COMPARISON.md
#
# Usage examples:
#   # 1. Full 2,000-ep LIBERO eval on a single SFT or RL checkpoint:
#   WORK_DIR=/data/pear_work PEAR_ROOT=/data/pear \
#   LIBERO_PYTHON=/data/envs/libero/bin/python SAM2_CHECKPOINT=/data/weights/sam2.1_hiera_large.pt \
#   MODEL=/data/runs/.../sft_full_a3_2ep/epoch_2.0 \
#   OUT_ROOT=/data/runs/.../eval_libero_full_2000ep \
#     bash pear_bridge/recipes/eval_libero_full_8xb300.sh
#
#   # 2. Sweep ALL saved SFT checkpoints (epoch_0.5, epoch_1.0, epoch_1.5, epoch_2.0) + final RL ckpt:
#   WORK_DIR=/data/pear_work PEAR_ROOT=/data/pear BASE_MODEL=/data/checkpoints/Qwen3.5-9B \
#   LIBERO_PYTHON=/data/envs/libero/bin/python SAM2_CHECKPOINT=/data/weights/sam2.1_hiera_large.pt \
#   SFT_OUT_DIR=/data/runs/.../sft_full_a3_2ep \
#   MODELS="/data/runs/.../rl_phase_b1_from_epoch_2.0_300steps/ckpt/global_step_300" \
#   OUT_ROOT=/data/runs/.../eval_libero_full_2000ep \
#     bash pear_bridge/recipes/eval_libero_full_8xb300.sh
set -euo pipefail

SCRIPT_DIR=$(cd -P "$(dirname "$0")" && pwd -P)
WIGGLE2CLICK_ROOT=${WIGGLE2CLICK_ROOT:-$(cd -P "$SCRIPT_DIR/../.." && pwd -P)}

if [ -z "${PEAR_ROOT:-}" ]; then
  CAND_ROOT=$(cd -L "$(dirname "$0")/../../.." && pwd -P)
  if [ -d "$CAND_ROOT/pear" ]; then
    PEAR_ROOT=$CAND_ROOT
  else
    PEAR_ROOT=""
  fi
fi

# ---- Core paths ----
WORK_DIR=${WORK_DIR:?set WORK_DIR (PEAR work dir containing envs/verl)}
OUT_ROOT=${OUT_ROOT:?set OUT_ROOT (output directory for LIBERO evaluation reports)}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
VLLM_PYTHON=${VLLM_PYTHON:-$VERL_ENV/bin/python}
LIBERO_PYTHON=${LIBERO_PYTHON:-$WORK_DIR/envs/libero/bin/python}
LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-${HOME:-/tmp}/.libero}
SAM2_CHECKPOINT=${SAM2_CHECKPOINT:-$WIGGLE2CLICK_ROOT/weights/sam2.1_hiera_large.pt}
BASE_MODEL=${BASE_MODEL:-}
EXTRA_PYTHONPATH=${EXTRA_PYTHONPATH:-}

# ---- Checkpoint inputs (set at least one of MODEL, MODELS, or SFT_OUT_DIR) ----
MODEL=${MODEL:-}
MODELS=${MODELS:-}
SFT_OUT_DIR=${SFT_OUT_DIR:-}

# ---- LIBERO Full Benchmark Protocol ----
# Default: 4 suites x 10 tasks x 50 official init states = 2,000 episodes (Full LIBERO)
SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
N_TASKS=${N_TASKS:-10}
N_TRIALS=${N_TRIALS:-50}
EVAL_MODE=${EVAL_MODE:-pure_air}
MAX_TURNS=${MAX_TURNS:-24}
PLANNER_TEMP=${PLANNER_TEMP:-0.0}
GROUNDER_TEMP=${GROUNDER_TEMP:-0.0}
MAX_TOKENS=${MAX_TOKENS:-4096}
MAX_FAIL_VIDEOS_PER_TASK=${MAX_FAIL_VIDEOS_PER_TASK:-2}
SKIP_EVAL_IF_DONE=${SKIP_EVAL_IF_DONE:-1}
EVAL_DRY_RUN=${EVAL_DRY_RUN:-0}

# ---- 8xB300 hardware & vLLM concurrency defaults ----
EVAL_GPUS=${EVAL_GPUS:-0,1,2,3,4,5,6,7}
IFS=',' read -r -a GPU_ARR <<< "$EVAL_GPUS"
NUM_GPUS=${#GPU_ARR[@]}
BASE_PORT=${BASE_PORT:-18200}
VLLM_GPU_MEM_UTIL=${VLLM_GPU_MEM_UTIL:-0.42}
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-16384}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-32}
VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:-"--reasoning-parser qwen3"}
export WIGGLE_PLANNER_FORMAT_MODE=${WIGGLE_PLANNER_FORMAT_MODE:-compat}
case "$WIGGLE_PLANNER_FORMAT_MODE" in
  compat|strict) ;;
  *) echo "Unknown WIGGLE_PLANNER_FORMAT_MODE: $WIGGLE_PLANNER_FORMAT_MODE" >&2; exit 1 ;;
esac
WORKERS_PER_GPU=${WORKERS_PER_GPU:-10}
STOP_RAY=${STOP_RAY:-0}

mkdir -p "$OUT_ROOT"
EVAL_LOG="$OUT_ROOT/eval_pipeline.log"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)][eval_libero_full] $*" | tee -a "$EVAL_LOG"
}

# Build ordered list of target checkpoints
TARGET_CKPTS=()
if [ -n "$SFT_OUT_DIR" ] && [ -d "$SFT_OUT_DIR" ]; then
  while IFS= read -r ep_dir; do
    [ -n "$ep_dir" ] && TARGET_CKPTS+=("$ep_dir")
  done < <(find "$SFT_OUT_DIR" -maxdepth 1 -mindepth 1 -type d -name 'epoch_*' | sort -V)
fi
if [ -n "$MODEL" ]; then
  TARGET_CKPTS+=("$MODEL")
fi
if [ -n "$MODELS" ]; then
  IFS=',' read -r -a _EXTRA_CKPTS <<< "$MODELS"
  for c in "${_EXTRA_CKPTS[@]}"; do
    c_trim=$(echo "$c" | xargs)
    [ -n "$c_trim" ] && TARGET_CKPTS+=("$c_trim")
  done
fi

if [ "${#TARGET_CKPTS[@]}" -eq 0 ]; then
  echo "[eval_libero_full] ERROR: set MODEL, MODELS (comma-separated), or SFT_OUT_DIR." >&2
  exit 1
fi

# shellcheck disable=SC2206
SUITE_ARR=($SUITES)
EXPECTED_TOTAL=$((${#SUITE_ARR[@]} * N_TASKS * N_TRIALS))

log "========================================================================"
log "Wiggle-to-Click 8xB300 Full LIBERO Evaluator"
log "  Protocol        : ${#SUITE_ARR[@]} suites (${SUITES}) x ${N_TASKS} tasks x ${N_TRIALS} trials = ${EXPECTED_TOTAL} eps"
log "  Eval Mode       : ${EVAL_MODE} | max_turns=${MAX_TURNS} | max_tokens=${MAX_TOKENS} | T_plan=${PLANNER_TEMP} T_gnd=${GROUNDER_TEMP}"
log "  GPUs            : ${EVAL_GPUS} (${NUM_GPUS} GPUs x ${WORKERS_PER_GPU} SAM2/EGL workers = $((NUM_GPUS * WORKERS_PER_GPU)) workers)"
log "  Checkpoints (${#TARGET_CKPTS[@]}): ${TARGET_CKPTS[*]}"
log "  OUT_ROOT        : ${OUT_ROOT}"
log "========================================================================"

if [ "$EVAL_DRY_RUN" = "1" ]; then
  for raw_ckpt in "${TARGET_CKPTS[@]}"; do
    label=$(basename "$raw_ckpt")
    if [ "$label" = "actor" ]; then
      label="$(basename "$(dirname "$raw_ckpt")")"
    fi
    log "[DRY-RUN] Would evaluate label=${label} path=${raw_ckpt} -> ${OUT_ROOT}/${label} (${EXPECTED_TOTAL} eps)"
  done
  exit 0
fi

if [ "$STOP_RAY" = "1" ] && [ -x "$VERL_ENV/bin/ray" ]; then
  log "STOP_RAY=1: stopping existing Ray cluster before launching 8-GPU evaluation..."
  "$VERL_ENV/bin/ray" stop --force >/dev/null 2>&1 || true
  sleep 3
fi

if [ -n "$PEAR_ROOT" ] && [ -f "$PEAR_ROOT/scripts/gpu_process_variables.sh" ]; then
  # shellcheck source=/dev/null
  source "$PEAR_ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
fi
CUDA_COMPAT_DIR=${CUDA_COMPAT_DIR:-$WORK_DIR/cuda-compat-13-0/usr/local/cuda-13.0/compat}
if [ -d "$CUDA_COMPAT_DIR" ]; then
  export LD_LIBRARY_PATH="$CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export LIBERO_CONFIG_PATH
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export VLLM_NO_USAGE_STATS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$WORK_DIR/cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$WORK_DIR/cache/triton}
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

ACTIVE_VLLM_PIDS=()
ACTIVE_WORKER_PIDS=()

cleanup_active() {
  for p in ${ACTIVE_WORKER_PIDS[@]+"${ACTIVE_WORKER_PIDS[@]}"}; do
    kill "$p" 2>/dev/null || true
  done
  for p in ${ACTIVE_VLLM_PIDS[@]+"${ACTIVE_VLLM_PIDS[@]}"}; do
    kill "$p" 2>/dev/null || true
  done
  ACTIVE_WORKER_PIDS=()
  ACTIVE_VLLM_PIDS=()
}
trap cleanup_active EXIT INT TERM

resolve_hf_dir() {
  local raw_path="$1"
  local label="$2"

  # 1. Already a standalone HuggingFace checkpoint (base model or SFT epoch_X.Y)
  if [ -f "$raw_path/config.json" ] && ls "$raw_path"/*.safetensors >/dev/null 2>&1; then
    echo "$raw_path"
    return 0
  fi

  # 2. PEAR RL FSDP2 checkpoint (global_step_K or global_step_K/actor) -> export once via verl.model_merger
  local actor_dir=""
  if ls "$raw_path/actor"/model_world_size_*.pt >/dev/null 2>&1; then
    actor_dir="$raw_path/actor"
  elif ls "$raw_path"/model_world_size_*.pt >/dev/null 2>&1; then
    actor_dir="$raw_path"
  fi

  if [ -n "$actor_dir" ]; then
    local export_dir="$OUT_ROOT/_exported_hf/${label}"
    if [ ! -f "$export_dir/config.json" ] || ! ls "$export_dir"/*.safetensors >/dev/null 2>&1; then
      log "Exporting FSDP2 RL actor checkpoint $actor_dir -> $export_dir via verl.model_merger..."
      mkdir -p "$export_dir"
      local verl_src="${PEAR_ROOT:+$PEAR_ROOT/3rdparty/verl/src:$PEAR_ROOT}"
      PYTHONPATH="${verl_src}${PYTHONPATH:+:$PYTHONPATH}" \
        "$VLLM_PYTHON" -m verl.model_merger merge \
          --backend fsdp \
          --local_dir "$actor_dir" \
          --target_dir "$export_dir" >> "$EVAL_LOG" 2>&1
      for aux in chat_template.jinja generation_config.json; do
        if [ ! -f "$export_dir/$aux" ]; then
          if [ -f "$actor_dir/huggingface/$aux" ]; then
            cp "$actor_dir/huggingface/$aux" "$export_dir/$aux"
          elif [ -n "$BASE_MODEL" ] && [ -f "$BASE_MODEL/$aux" ]; then
            cp "$BASE_MODEL/$aux" "$export_dir/$aux"
          fi
        fi
      done
    fi
    echo "$export_dir"
    return 0
  fi

  log "ERROR: '$raw_path' is neither a standalone HF dir (config.json + *.safetensors) nor a PEAR FSDP2 actor checkpoint."
  return 1
}

EVAL_DIRS=()
for raw_ckpt in "${TARGET_CKPTS[@]}"; do
  # Build a clean, collision-free label for this checkpoint
  bn=$(basename "$raw_ckpt")
  parent_bn=$(basename "$(dirname "$raw_ckpt")")
  if [ "$bn" = "actor" ]; then
    CKPT_LABEL="$parent_bn"
  elif [[ "$bn" == epoch_* ]] || [[ "$bn" == global_step_* ]]; then
    CKPT_LABEL="${parent_bn}_${bn}"
  else
    CKPT_LABEL="$bn"
  fi
  CKPT_OUT="$OUT_ROOT/$CKPT_LABEL"
  mkdir -p "$CKPT_OUT/logs"
  EVAL_DIRS+=("$CKPT_OUT")

  # Check if already completed (resume-safe)
  if [ "$SKIP_EVAL_IF_DONE" = "1" ] && [ -f "$CKPT_OUT/summary_report.json" ]; then
    IS_DONE=$("$LIBERO_PYTHON" -c "
import json, sys
d = json.load(open(sys.argv[1]))
ok = int(d.get('completed', 0)) >= int(sys.argv[2]) and int(d.get('errors', 0)) == 0
print('1' if ok else '0')
" "$CKPT_OUT/summary_report.json" "$EXPECTED_TOTAL" 2>/dev/null || echo "0")
    if [ "$IS_DONE" = "1" ]; then
      log "SKIP [$CKPT_LABEL]: Already completed ${EXPECTED_TOTAL}/${EXPECTED_TOTAL} episodes with 0 errors at $CKPT_OUT."
      continue
    fi
  fi

  HF_DIR=$(resolve_hf_dir "$raw_ckpt" "$CKPT_LABEL")
  SERVED_NAME="wiggle-eval-${CKPT_LABEL}"
  log "=== Evaluating [$CKPT_LABEL] (HF: $HF_DIR) -> $CKPT_OUT ==="

  # 1. Initialize resume-safe trial-major queue
  PYTHONPATH="${WIGGLE2CLICK_ROOT}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" \
    "$LIBERO_PYTHON" -u "$WIGGLE2CLICK_ROOT/scripts/eval_pure_air_1000ep_pool.py" \
      init_queue \
      --out-dir "$CKPT_OUT" \
      --suites "${SUITE_ARR[@]}" \
      --n-trials "$N_TRIALS" 2>&1 | tee -a "$EVAL_LOG"

  PENDING_N=$(wc -l < "$CKPT_OUT/_queue.jsonl" | tr -d ' ')
  if [ "${PENDING_N:-0}" -eq 0 ]; then
    log "[$CKPT_LABEL] Queue has 0 pending episodes; regenerating final report."
    PYTHONPATH="${WIGGLE2CLICK_ROOT}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" \
      "$LIBERO_PYTHON" -u "$WIGGLE2CLICK_ROOT/scripts/eval_pure_air_1000ep_pool.py" \
        report \
        --out-dir "$CKPT_OUT" \
        --model-label "$CKPT_LABEL" \
        --mode "$EVAL_MODE" \
        --suites "${SUITE_ARR[@]}" \
        --n-tasks "$N_TASKS" \
        --n-trials "$N_TRIALS" 2>&1 | tee -a "$EVAL_LOG"
    continue
  fi

  # 2. Launch 1x TP=1 vLLM server per GPU across EVAL_GPUS
  ACTIVE_VLLM_PIDS=()
  ACTIVE_WORKER_PIDS=()
  PORTS=()
  # shellcheck disable=SC2206
  VLLM_EXTRA_ARR=($VLLM_EXTRA_ARGS)
  if [ "$WIGGLE_PLANNER_FORMAT_MODE" = strict ]; then
    # Keep raw Qwen thinking delimiters in message.content for the shared strict parser.
    raw_args=()
    for ((i = 0; i < ${#VLLM_EXTRA_ARR[@]}; i++)); do
      case "${VLLM_EXTRA_ARR[$i]}" in
        --reasoning-parser) i=$((i + 1)) ;;
        --reasoning-parser=*) ;;
        *) raw_args+=("${VLLM_EXTRA_ARR[$i]}") ;;
      esac
    done
    VLLM_EXTRA_ARR=("${raw_args[@]}")
  fi

  for idx in "${!GPU_ARR[@]}"; do
    gpu="${GPU_ARR[$idx]}"
    port=$((BASE_PORT + idx))
    PORTS+=("$port")
    log "  Launching vLLM server on GPU ${gpu} (port ${port}, util=${VLLM_GPU_MEM_UTIL})..."
    CUDA_VISIBLE_DEVICES="$gpu" \
      "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
        --model "$HF_DIR" \
        --served-model-name "$SERVED_NAME" \
        --host 127.0.0.1 \
        --port "$port" \
        --dtype bfloat16 \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization "$VLLM_GPU_MEM_UTIL" \
        --max-model-len "$VLLM_MAX_MODEL_LEN" \
        --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
        --enable-prefix-caching \
        --trust-remote-code \
        ${VLLM_EXTRA_ARR[@]+"${VLLM_EXTRA_ARR[@]}"} \
        > "$CKPT_OUT/logs/vllm_${port}_gpu${gpu}.log" 2>&1 < /dev/null &
    ACTIVE_VLLM_PIDS+=($!)
  done

  # Wait for all vLLM servers to become healthy
  for idx in "${!PORTS[@]}"; do
    port="${PORTS[$idx]}"
    gpu="${GPU_ARR[$idx]}"
    vpid="${ACTIVE_VLLM_PIDS[$idx]}"
    READY=0
    for tick in $(seq 1 180); do
      if curl -sf --noproxy '*' "http://127.0.0.1:${port}/v1/models" | grep -q "$SERVED_NAME"; then
        log "  vLLM GPU ${gpu} (port ${port}) READY in $((tick * 2))s."
        READY=1
        break
      fi
      if ! kill -0 "$vpid" 2>/dev/null; then
        log "ERROR: vLLM on GPU ${gpu} (port ${port}) exited early! Tail:"
        tail -n 40 "$CKPT_OUT/logs/vllm_${port}_gpu${gpu}.log" | tee -a "$EVAL_LOG"
        cleanup_active
        exit 1
      fi
      sleep 2
    done
    if [ "$READY" != "1" ]; then
      log "ERROR: Timed out waiting for vLLM on GPU ${gpu} (port ${port})."
      cleanup_active
      exit 1
    fi
  done

  # 3. Launch WORKERS_PER_GPU persistent SAM 2.1 + hardware EGL workers per GPU
  log "  Launching $((NUM_GPUS * WORKERS_PER_GPU)) persistent SAM 2.1 + EGL workers across GPUs=${EVAL_GPUS}..."
  WID=0
  for idx in "${!GPU_ARR[@]}"; do
    gpu="${GPU_ARR[$idx]}"
    port="${PORTS[$idx]}"
    for _ in $(seq 1 "$WORKERS_PER_GPU"); do
      wpad=$(printf "%02d" "$WID")
      CUDA_VISIBLE_DEVICES="$gpu" \
      MUJOCO_EGL_DEVICE_ID="$gpu" \
      MUJOCO_GL=egl \
      PYOPENGL_PLATFORM=egl \
      WIGGLE_FAST_MUJOCO_STEP=1 \
      WIGGLE_SKIP_UNUSED_CAM_OBS=1 \
      WIGGLE_SAM2_BF16_CACHE=1 \
      WIGGLE_SAM2_CUDNN_SDPA=1 \
      WIGGLE_SAM2_BATCH_TRACK=1 \
      WIGGLE_SAM2_FAST_MEM_ATTN=1 \
      WIGGLE_SAM2_FAST_MEM_KV=1 \
      OMP_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 \
      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
      PYTHONPATH="${WIGGLE2CLICK_ROOT}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" \
        "$LIBERO_PYTHON" -u "$WIGGLE2CLICK_ROOT/scripts/eval_pure_air_1000ep_pool.py" \
          worker \
          --worker-id "$WID" \
          --out-dir "$CKPT_OUT" \
          --base-url "http://127.0.0.1:${port}/v1" \
          --model "$SERVED_NAME" \
          --model-label "$CKPT_LABEL" \
          --sam2-ckpt "$SAM2_CHECKPOINT" \
          --mode "$EVAL_MODE" \
          --suites "${SUITE_ARR[@]}" \
          --n-tasks "$N_TASKS" \
          --n-trials "$N_TRIALS" \
          --max-turns "$MAX_TURNS" \
          --planner-temp "$PLANNER_TEMP" \
          --grounder-temp "$GROUNDER_TEMP" \
          --max-tokens "$MAX_TOKENS" \
          --max-fail-videos-per-task "$MAX_FAIL_VIDEOS_PER_TASK" \
          --gpu-id 0 \
          > "$CKPT_OUT/logs/worker_${wpad}_gpu${gpu}_p${port}.log" 2>&1 < /dev/null &
      ACTIVE_WORKER_PIDS+=($!)
      WID=$((WID + 1))
      sleep 0.25
    done
  done

  # Wait for all workers to drain the queue
  WORKER_FAILS=0
  for wp in "${ACTIVE_WORKER_PIDS[@]}"; do
    if ! wait "$wp"; then
      WORKER_FAILS=$((WORKER_FAILS + 1))
    fi
  done
  log "  All workers finished for [$CKPT_LABEL] (non-zero worker exits: ${WORKER_FAILS})."

  # Shut down vLLM servers cleanly before moving to next checkpoint
  cleanup_active
  sleep 4

  # Final report for this checkpoint
  PYTHONPATH="${WIGGLE2CLICK_ROOT}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" \
    "$LIBERO_PYTHON" -u "$WIGGLE2CLICK_ROOT/scripts/eval_pure_air_1000ep_pool.py" \
      report \
      --out-dir "$CKPT_OUT" \
      --model-label "$CKPT_LABEL" \
      --mode "$EVAL_MODE" \
      --suites "${SUITE_ARR[@]}" \
      --n-tasks "$N_TASKS" \
      --n-trials "$N_TRIALS" 2>&1 | tee -a "$EVAL_LOG"
done

# 4. Generate unified cross-checkpoint comparison table
PYTHONPATH="${WIGGLE2CLICK_ROOT}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" \
  "$LIBERO_PYTHON" -u "$WIGGLE2CLICK_ROOT/scripts/eval_pure_air_1000ep_pool.py" \
    summarize_many \
    --eval-dirs "${EVAL_DIRS[@]}" \
    --out-md "$OUT_ROOT/LIBERO_FULL_COMPARISON.md" \
    --out-json "$OUT_ROOT/LIBERO_FULL_COMPARISON.json" 2>&1 | tee -a "$EVAL_LOG"

log "========================================================================"
log "LIBERO FULL EVALUATION COMPLETE! Comparison table:"
cat "$OUT_ROOT/LIBERO_FULL_COMPARISON.md" | tee -a "$EVAL_LOG"
log "========================================================================"
