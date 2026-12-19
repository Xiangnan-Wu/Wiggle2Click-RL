#!/usr/bin/env bash
# Multi-node 8xB300 (288 GB HBM3e/GPU) Ray cluster node bootstrapper for Wiggle-to-Click x PEAR GRPO.
#
# Supports dedicated trainer and rollout/sim nodes (pure separate_async, HYBRID_ENGINE=0):
#   - Node 0 (trainer, Ray head):
#       ROLE=trainer WORK_DIR=... bash pear_bridge/recipes/start_ray_multinode_b300.sh
#   - Node 1..K (rollout + SAM 2.1 / EGL simulators):
#       ROLE=rollout HEAD_ADDRESS=<node0_ip>:6379 WORK_DIR=... bash pear_bridge/recipes/start_ray_multinode_b300.sh
#   - Additional trainer node (optional):
#       ROLE=trainer HEAD_ADDRESS=<node0_ip>:6379 WORK_DIR=... bash pear_bridge/recipes/start_ray_multinode_b300.sh
#
# Can also be called with positional args: start_ray_multinode_b300.sh <trainer|rollout> [head_ip:port]
set -euo pipefail

SCRIPT_DIR=$(cd -P "$(dirname "$0")" && pwd -P)
if [ -z "${PEAR_ROOT:-}" ]; then
  CAND_ROOT=$(cd -L "$(dirname "$0")/../../.." && pwd -P)
  if [ -d "$CAND_ROOT/pear" ]; then
    PEAR_ROOT=$CAND_ROOT
  else
    echo "[start_ray_multinode_b300] ERROR: set PEAR_ROOT to your mit-han-lab/pear checkout." >&2
    exit 1
  fi
fi
ROOT=$PEAR_ROOT

ROLE=${1:-${ROLE:?set ROLE=trainer or ROLE=rollout}}
HEAD_ADDRESS=${2:-${HEAD_ADDRESS:-}}

WORK_DIR=${WORK_DIR:?set WORK_DIR (PEAR work dir containing envs/verl)}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear_wiggle_b300}
RAY_GPUS=${RAY_GPUS:-0,1,2,3,4,5,6,7}
PORT=${PORT:-6379}
NODE_IP=${NODE_IP:-}
NUM_CPUS=${NUM_CPUS:-$(nproc 2>/dev/null || echo 128)}
OBJECT_STORE_GB=${OBJECT_STORE_GB:-128}
RAY_DETACH=${RAY_DETACH:-0}
MIN_WORKER_PORT=${MIN_WORKER_PORT:-3000}
MAX_WORKER_PORT=${MAX_WORKER_PORT:-5999}

IFS=',' read -r -a _GPU_ARR <<< "$RAY_GPUS"
NUM_GPUS=${NUM_GPUS:-${#_GPU_ARR[@]}}

case "$ROLE" in
  trainer)
    TRAINER_SLOTS=${TRAINER_SLOTS:-$NUM_GPUS}
    ROLLOUT_SLOTS=${ROLLOUT_SLOTS:-0}
    WIGGLE_SERVERS=${WIGGLE_SERVERS:-0}
    LIBERO_SERVERS=${LIBERO_SERVERS:-0}
    if (( ROLLOUT_SLOTS > 0 )); then
      (( TRAINER_SLOTS + ROLLOUT_SLOTS == NUM_GPUS && WIGGLE_SERVERS > 0 )) || exit 1
      RESOURCES="{\"trainer\": ${TRAINER_SLOTS}, \"rollout\": ${ROLLOUT_SLOTS}, \"wiggle_libero\": ${WIGGLE_SERVERS}, \"libero\": ${LIBERO_SERVERS}}"
    else
      RESOURCES="{\"trainer\": ${TRAINER_SLOTS}}"
    fi
    ;;
  rollout)
    : "${HEAD_ADDRESS:?ROLE=rollout requires HEAD_ADDRESS=<head_ip>:<port>}"
    TRAINER_SLOTS=${TRAINER_SLOTS:-0}
    ROLLOUT_SLOTS=${ROLLOUT_SLOTS:-$NUM_GPUS}
    # 16 warm SAM 2.1 + EGL workers/GPU x 8 B300 GPUs = 128 slots (~58 GB SAM2 + ~150 GB vLLM = 208/288 GB/GPU)
    WIGGLE_SERVERS=${WIGGLE_SERVERS:-$((NUM_GPUS * 16))}
    LIBERO_SERVERS=${LIBERO_SERVERS:-$WIGGLE_SERVERS}
    RESOURCES="{\"rollout\": ${ROLLOUT_SLOTS}, \"wiggle_libero\": ${WIGGLE_SERVERS}, \"libero\": ${LIBERO_SERVERS}}"
    ;;
  *)
    echo "[start_ray_multinode_b300] ERROR: unknown ROLE='$ROLE' (expected: trainer | rollout)" >&2
    exit 1
    ;;
esac

# Create strictly node-local cache/tmp dirs so multi-node Triton/Inductor/vLLM/SAM2-RR never race on shared NFS/Lustre
mkdir -p -m 700 "$LOCAL_DIR"
mkdir -p "$LOCAL_DIR/ray" "$LOCAL_DIR/inductor" "$LOCAL_DIR/triton" "$LOCAL_DIR/vllm" "$LOCAL_DIR/torch_extensions" "$LOCAL_DIR/cuda" "$LOCAL_DIR/fa4_cute"
rm -f "$LOCAL_DIR"/.wiggle_sam2_gpu_rr_* 2>/dev/null || true

export LOCAL_DIR
export RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
export RAY_local_fs_capacity_threshold=${RAY_local_fs_capacity_threshold:-0.99}

RAY=$VERL_ENV/bin/ray
if [ ! -x "$RAY" ]; then
  echo "[start_ray_multinode_b300] ERROR: Ray binary not found at $RAY (check WORK_DIR / VERL_ENV)." >&2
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

# Verify ephemeral port range does not collide with Ray worker ports (protects TCPStore & JointGrounderProxy bind(0))
if [ -r /proc/sys/net/ipv4/ip_local_port_range ]; then
  read -r first_ephemeral_port _ < /proc/sys/net/ipv4/ip_local_port_range
  if [ "$first_ephemeral_port" -le "$MAX_WORKER_PORT" ]; then
    echo "[start_ray_multinode_b300] WARNING: ephemeral ports start at $first_ephemeral_port <= MAX_WORKER_PORT=$MAX_WORKER_PORT" >&2
  fi
fi

CONNECT_ARGS=()
if [ -z "$HEAD_ADDRESS" ]; then
  CONNECT_ARGS=(--head --port="$PORT" --include-dashboard=false)
else
  CONNECT_ARGS=(--address="$HEAD_ADDRESS")
fi

IP_ARGS=()
if [ -n "$NODE_IP" ]; then
  IP_ARGS=(--node-ip-address="$NODE_IP")
fi

BLOCK_ARGS=(--block)
if [ "$RAY_DETACH" = "1" ]; then
  BLOCK_ARGS=()
fi

cd "$ROOT"
echo "[start_ray_multinode_b300] host=$(hostname) role=${ROLE} head=${HEAD_ADDRESS:-SELF:$PORT} GPUs=${RAY_GPUS}(${NUM_GPUS}) CPUs=${NUM_CPUS} ObjectStore=${OBJECT_STORE_GB}GB resources=${RESOURCES}"

PYTHONPATH="$ROOT/pear/utils/sitecustomize${PYTHONPATH:+:$PYTHONPATH}" \
CUDA_VISIBLE_DEVICES="$RAY_GPUS" \
exec "$RAY" start \
  "${CONNECT_ARGS[@]}" \
  ${IP_ARGS[@]+"${IP_ARGS[@]}"} \
  ${BLOCK_ARGS[@]+"${BLOCK_ARGS[@]}"} \
  --num-cpus="$NUM_CPUS" \
  --num-gpus="$NUM_GPUS" \
  --resources="$RESOURCES" \
  --temp-dir="$RAY_TMPDIR" \
  --object-store-memory=$((OBJECT_STORE_GB * 1024 * 1024 * 1024)) \
  --min-worker-port="$MIN_WORKER_PORT" \
  --max-worker-port="$MAX_WORKER_PORT" \
  --disable-usage-stats
