#!/usr/bin/env bash
# Single-node 8xB300 (288 GB HBM3e/GPU) Ray head bootstrapper for Wiggle-to-Click x PEAR GRPO.
#
# Resource layout (no GPU model assertion — runs on any 8-GPU node with B300 high-speed defaults):
#   - GPUs 0-3: Trainer (FSDP=4, Ulysses SP=4) + Hybrid Rollout vLLM replicas when HYBRID_ENGINE=1
#   - GPUs 4-7: 4x Always-On Standalone TP=1 vLLM Rollout + 64x warm SAM 2.1 / MuJoCo EGL workers (16/GPU)
#   - Default Phase B.1 (WIGGLE_JOINT_GROUNDER=1, START_GROUNDER=0): ZERO extra Frozen Grounder process needed!
#   - Optional Phase A (START_GROUNDER=1): colocates a 0.18-util (~52 GB) Frozen Grounder vLLM on GPU 7.
#
# Usage:
#   WORK_DIR=/data/pear_work MODEL=/path/to/Qwen3.5-9B bash start_ray_8xb300.sh
#   # Run detached in background (used by run_8xb300.sh AUTO_START_RAY=1):
#   RAY_DETACH=1 WORK_DIR=/data/pear_work MODEL=/path/to/Qwen3.5-9B bash start_ray_8xb300.sh
set -euo pipefail

SCRIPT_DIR=$(cd -P "$(dirname "$0")" && pwd -P)
if [ -z "${PEAR_ROOT:-}" ]; then
  CAND_ROOT=$(cd -L "$(dirname "$0")/../../.." && pwd -P)
  if [ -d "$CAND_ROOT/pear" ]; then
    PEAR_ROOT=$CAND_ROOT
  else
    echo "[start_ray_8xb300] ERROR: set PEAR_ROOT to your mit-han-lab/pear checkout." >&2
    exit 1
  fi
fi
ROOT=$PEAR_ROOT
WORK_DIR=${WORK_DIR:?set WORK_DIR (PEAR work dir containing envs/verl)}
MODEL=${MODEL:-}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear_wiggle_b300}

RAY_GPUS=${RAY_GPUS:-0,1,2,3,4,5,6,7}
TRAINER_SLOTS=${TRAINER_SLOTS:-4}
ROLLOUT_SLOTS=${ROLLOUT_SLOTS:-4}
WIGGLE_SERVERS=${WIGGLE_SERVERS:-64}
LIBERO_SERVERS=${LIBERO_SERVERS:-64}
PORT=${PORT:-6379}
NUM_CPUS=${NUM_CPUS:-$(nproc 2>/dev/null || echo 128)}
OBJECT_STORE_GB=${OBJECT_STORE_GB:-128}
RAY_DETACH=${RAY_DETACH:-0}

# Optional Frozen Grounder for Phase A (WIGGLE_JOINT_GROUNDER=0); disabled by default for Phase B.1 joint GRPO
START_GROUNDER=${START_GROUNDER:-0}
GROUNDER_GPU=${GROUNDER_GPU:-7}
GROUNDER_GPU_MEM_UTIL=${GROUNDER_GPU_MEM_UTIL:-0.18}
GROUNDER_PORT=${GROUNDER_PORT:-18100}
GROUNDER_SERVED_NAME=${GROUNDER_SERVED_NAME:-qwen35-9b}

# Count GPUs from RAY_GPUS CSV without ever checking GPU hardware model name
IFS=',' read -r -a _GPU_ARR <<< "$RAY_GPUS"
NUM_GPUS=${NUM_GPUS:-${#_GPU_ARR[@]}}

mkdir -p -m 700 "$LOCAL_DIR"
export RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
# Avoid spurious 95%-full eviction warnings on large shared TB storage
export RAY_local_fs_capacity_threshold=${RAY_local_fs_capacity_threshold:-0.99}
RAY=$VERL_ENV/bin/ray
VLLM=$VERL_ENV/bin/vllm

if [ ! -x "$RAY" ]; then
  echo "[start_ray_8xb300] ERROR: Ray binary not found at $RAY (check WORK_DIR / VERL_ENV)." >&2
  exit 1
fi

if [ -f "$ROOT/scripts/gpu_process_variables.sh" ]; then
  # shellcheck source=/dev/null
  source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
fi
CUDA_COMPAT_DIR=${CUDA_COMPAT_DIR:-$WORK_DIR/cuda-compat-13-0/usr/local/cuda-13.0/compat}
if [ -d "$CUDA_COMPAT_DIR" ]; then
  export LD_LIBRARY_PATH="$CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# 1. Optional Frozen Grounder vLLM server (only for Phase A; skipped in Phase B.1 joint GRPO)
if [ "$START_GROUNDER" = "1" ]; then
  : "${MODEL:?set MODEL (path to Qwen3.5-9B weights) when START_GROUNDER=1}"
  if curl -sf "http://127.0.0.1:${GROUNDER_PORT}/health" >/dev/null 2>&1; then
    echo "[start_ray_8xb300] Frozen Grounder already healthy on 127.0.0.1:${GROUNDER_PORT}"
  else
    GROUNDER_LOG="$LOCAL_DIR/grounder_vllm.log"
    echo "[start_ray_8xb300] Launching Phase A frozen Grounder vLLM on GPU ${GROUNDER_GPU} (port ${GROUNDER_PORT}) -> ${GROUNDER_LOG}"
    CUDA_VISIBLE_DEVICES="$GROUNDER_GPU" "$VLLM" serve "$MODEL" \
      --served-model-name "$GROUNDER_SERVED_NAME" \
      --host 127.0.0.1 \
      --port "$GROUNDER_PORT" \
      --tensor-parallel-size 1 \
      --dtype bfloat16 \
      --max-model-len 4096 \
      --max-num-seqs 128 \
      --gpu-memory-utilization "$GROUNDER_GPU_MEM_UTIL" \
      --enable-prefix-caching \
      --trust-remote-code \
      > "$GROUNDER_LOG" 2>&1 &
    GROUNDER_PID=$!
    echo "$GROUNDER_PID" > "$LOCAL_DIR/grounder_vllm.pid"
    echo "[start_ray_8xb300] Waiting for Grounder /health (pid=${GROUNDER_PID})..."
    for _ in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:${GROUNDER_PORT}/health" >/dev/null 2>&1; then
        echo "[start_ray_8xb300] Frozen Grounder READY on http://127.0.0.1:${GROUNDER_PORT}/v1"
        break
      fi
      if ! kill -0 "$GROUNDER_PID" 2>/dev/null; then
        echo "[start_ray_8xb300] ERROR: Grounder exited early. Tail of ${GROUNDER_LOG}:" >&2
        tail -n 40 "$GROUNDER_LOG" >&2
        exit 1
      fi
      sleep 2
    done
  fi
fi

# 2. Start single-node 8-GPU Ray head from $ROOT so Ray actors resolve PEAR relative paths
cd "$ROOT"
mkdir -p "$RAY_TMPDIR"
RESOURCES="{\"trainer\": ${TRAINER_SLOTS}, \"rollout\": ${ROLLOUT_SLOTS}, \"wiggle_libero\": ${WIGGLE_SERVERS}, \"libero\": ${LIBERO_SERVERS}}"
echo "[start_ray_8xb300] Starting Ray head on GPUs=${RAY_GPUS} (count=${NUM_GPUS}) CPUs=${NUM_CPUS} ObjectStore=${OBJECT_STORE_GB}GB resources=${RESOURCES}"

BLOCK_ARGS=(--block)
if [ "$RAY_DETACH" = "1" ]; then
  BLOCK_ARGS=()
fi

PYTHONPATH="$ROOT/pear/utils/sitecustomize${PYTHONPATH:+:$PYTHONPATH}" \
CUDA_VISIBLE_DEVICES="$RAY_GPUS" \
exec "$RAY" start --head "${BLOCK_ARGS[@]}" \
  --port="$PORT" \
  --include-dashboard=false \
  --num-cpus="$NUM_CPUS" \
  --num-gpus="$NUM_GPUS" \
  --resources="$RESOURCES" \
  --temp-dir="$RAY_TMPDIR" \
  --object-store-memory=$((OBJECT_STORE_GB * 1024 * 1024 * 1024)) \
  --min-worker-port=3000 \
  --max-worker-port=5999 \
  --disable-usage-stats
