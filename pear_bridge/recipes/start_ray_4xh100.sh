#!/usr/bin/env bash
# Single-node 4xH100 (80 GB) bootstrapper for Wiggle-to-Click x PEAR Phase A:
#   - GPU 3:   Colocated Frozen Qwen3.5-9B vLLM Grounder (--gpu-memory-utilization 0.40 ~= 32 GB, port 18100)
#              + 16 warm SAM 2.1 Hiera-Large & hardware EGL LIBERO workers (~35 GB -> ~67/80 GB total, max throughput)
#   - GPU 0-2: Ray head offering {"trainer": 2, "rollout": 1, "wiggle_libero": 16, "libero": 16}
#
# Usage:
#   WORK_DIR=/data/pear MODEL=/path/to/Qwen3.5-9B bash start_ray_4xh100.sh
set -euo pipefail

ROOT=${PEAR_ROOT:-$(cd -L "$(dirname "$0")/../../.." && pwd -P)}
WORK_DIR=${WORK_DIR:?set WORK_DIR (PEAR work dir containing envs/verl)}
MODEL=${MODEL:?set MODEL (path to existing Qwen3.5-9B weights)}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear_wiggle}
GROUNDER_GPU=${GROUNDER_GPU:-3}
GROUNDER_GPU_MEM_UTIL=${GROUNDER_GPU_MEM_UTIL:-0.40}
RAY_GPUS=${RAY_GPUS:-0,1,2}
GROUNDER_PORT=${GROUNDER_PORT:-18100}
GROUNDER_SERVED_NAME=${GROUNDER_SERVED_NAME:-qwen35-9b}
WIGGLE_SERVERS=${WIGGLE_SERVERS:-12}
LIBERO_SERVERS=${LIBERO_SERVERS:-12}
PORT=${PORT:-6379}
NUM_CPUS=${NUM_CPUS:-64}
OBJECT_STORE_GB=${OBJECT_STORE_GB:-32}
START_GROUNDER=${START_GROUNDER:-1}

mkdir -p -m 700 "$LOCAL_DIR"
export RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
# Avoid spurious 95%-full warnings on large shared TB disks that still have hundreds of GB free
export RAY_local_fs_capacity_threshold=${RAY_local_fs_capacity_threshold:-0.99}
RAY=$VERL_ENV/bin/ray
VLLM=$VERL_ENV/bin/vllm

if [ -f "$ROOT/scripts/gpu_process_variables.sh" ]; then
  # shellcheck source=/dev/null
  source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
fi
CUDA_COMPAT_DIR=${CUDA_COMPAT_DIR:-$WORK_DIR/cuda-compat-13-0/usr/local/cuda-13.0/compat}
if [ -d "$CUDA_COMPAT_DIR" ]; then
  export LD_LIBRARY_PATH="$CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# 1. Start Frozen Grounder vLLM server on GPU 3 (unless skipped or already healthy)
if [ "$START_GROUNDER" = "1" ]; then
  if curl -sf "http://127.0.0.1:${GROUNDER_PORT}/health" >/dev/null 2>&1; then
    echo "[start_ray_4xh100] Frozen Grounder already healthy on 127.0.0.1:${GROUNDER_PORT}"
  else
    GROUNDER_LOG="$LOCAL_DIR/grounder_vllm.log"
    echo "[start_ray_4xh100] Launching frozen Grounder vLLM on GPU ${GROUNDER_GPU} (port ${GROUNDER_PORT}) -> ${GROUNDER_LOG}"
    CUDA_VISIBLE_DEVICES="$GROUNDER_GPU" "$VLLM" serve "$MODEL" \
      --served-model-name "$GROUNDER_SERVED_NAME" \
      --host 127.0.0.1 \
      --port "$GROUNDER_PORT" \
      --tensor-parallel-size 1 \
      --dtype bfloat16 \
      --max-model-len 4096 \
      --max-num-seqs 64 \
      --gpu-memory-utilization "$GROUNDER_GPU_MEM_UTIL" \
      --enable-prefix-caching \
      --trust-remote-code \
      > "$GROUNDER_LOG" 2>&1 &
    GROUNDER_PID=$!
    echo "$GROUNDER_PID" > "$LOCAL_DIR/grounder_vllm.pid"
    echo "[start_ray_4xh100] Waiting for Grounder /health (pid=${GROUNDER_PID})..."
    for _ in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:${GROUNDER_PORT}/health" >/dev/null 2>&1; then
        echo "[start_ray_4xh100] Frozen Grounder READY on http://127.0.0.1:${GROUNDER_PORT}/v1"
        break
      fi
      if ! kill -0 "$GROUNDER_PID" 2>/dev/null; then
        echo "[start_ray_4xh100] ERROR: Grounder exited early. Tail of ${GROUNDER_LOG}:" >&2
        tail -n 40 "$GROUNDER_LOG" >&2
        exit 1
      fi
      sleep 2
    done
  fi
fi

# 2. Start single-node Ray head on GPUs 0,1,2 carrying BOTH trainer(2) and rollout(1) + sim server slots
#    (WiggleLiberoEnv workers self-assign onto GPU 3 via WIGGLE_SAM2_GPUS=3 for SAM 2.1 + hardware EGL)
#    Run from $ROOT so Ray actors resolve relative PEAR config paths (e.g. pear/agent_loop/dataset.py).
cd "$ROOT"
RESOURCES="{\"trainer\": 2, \"rollout\": 1, \"wiggle_libero\": ${WIGGLE_SERVERS}, \"libero\": ${LIBERO_SERVERS}}"
echo "[start_ray_4xh100] Starting Ray head on GPUs ${RAY_GPUS} with resources=${RESOURCES}"

PYTHONPATH="$ROOT/pear/utils/sitecustomize${PYTHONPATH:+:$PYTHONPATH}" \
CUDA_VISIBLE_DEVICES="$RAY_GPUS" \
exec "$RAY" start --head --block \
  --port="$PORT" \
  --num-cpus="$NUM_CPUS" \
  --num-gpus=3 \
  --resources="$RESOURCES" \
  --object-store-memory=$((OBJECT_STORE_GB * 1024 * 1024 * 1024)) \
  --min-worker-port=3000 \
  --max-worker-port=5999 \
  --disable-usage-stats
