#!/usr/bin/env bash
# One invocation per AIDI pod, with all eight local devices visible.
set -euo pipefail
package=${WORKING_PATH:?AIDI package directory required}
if [[ -f "$package/cluster.env" ]]; then
  source "$package/cluster.env"
fi
unset RESUME_FROM RESET_OPTIMIZER WIGGLE_RESUME_STEP20 WIGGLE_STAGE_SEQUENCE DRY_RUN
source "$package/v2-common.sh"
[[ "$AIDI_RL_INIT_MODEL" == */epoch_4.0 ]] || { echo 'Expected SFT4500 epoch_4.0' >&2; exit 1; }

export NODE_RANK=${NODE_RANK:-${RANK:-${SLURM_NODEID:-${OMPI_COMM_WORLD_RANK:-}}}}
export WORLD_NODES=${WORLD_NODES:-${NNODES:-${SLURM_NNODES:-${WORLD_SIZE:-2}}}}
if [[ "$WORLD_NODES" != 2 || ! "$NODE_RANK" =~ ^[01]$ ]]; then
  echo 'Expected two pods with NODE_RANK or RANK equal to 0 and 1. Do not launch per GPU.' >&2
  exit 1
fi
export RAY_PORT=${RAY_PORT:-6379}
if [[ -n ${HEAD_ADDRESS:-} ]]; then
  RAY_PORT=${HEAD_ADDRESS##*:}
else
  export HEAD_ADDRESS="${HEAD_HOST:-${MASTER_ADDR:?Set MASTER_ADDR to the rank 0 host}}:$RAY_PORT"
fi
if [[ ! "$HEAD_ADDRESS" =~ ^[^:[:space:]]+:[0-9]+$ || ! $RAY_PORT =~ ^[1-9][0-9]{0,4}$ ]] ||
   (( RAY_PORT > 65535 )); then
  echo 'Expected HEAD_ADDRESS=host:port with the Ray port on rank 0' >&2
  exit 1
fi
export WIGGLE_V2_FRESH_2X8=1
export WIGGLE_V2_SPLIT=${WIGGLE_V2_SPLIT:-4+12}
case "$WIGGLE_V2_SPLIT" in
  4+12) trainer=4; rollout=12 ;;
  8+8)  trainer=8; rollout=8 ;;
  *) echo 'WIGGLE_V2_SPLIT must be 4+12 or 8+8' >&2; exit 1 ;;
esac
export TRAINER_NNODES=1 TRAINER_GPUS_PER_NODE=$trainer
# These describe the dedicated rollout pod. The recipe adds the mixed pod's replicas.
export ROLLOUT_NNODES=1 ROLLOUT_GPUS_PER_NODE=8
export RAY_GPUS=0,1,2,3,4,5,6,7 NUM_GPUS=8 GPUS_PER_NODE=8
export WIGGLE_SAM2_GPUS="$RAY_GPUS" FSDP_SIZE=$trainer SP=4 TP=1 HYBRID_ENGINE=0
export BATCH=32 N=8 WIGGLE_MAX_TURNS=24 WIGGLE_GROUNDER_PROXY_HOST=auto
export WIGGLE_SESSION_CAP=${WIGGLE_SESSION_CAP:-$((16 * rollout))}
if [[ ! "$WIGGLE_SESSION_CAP" =~ ^[1-9][0-9]*$ ]] || (( WIGGLE_SESSION_CAP % rollout || WIGGLE_SESSION_CAP % N )); then
  echo "WIGGLE_SESSION_CAP must be divisible by both $rollout and $N" >&2
  exit 1
fi
export SESSIONS_PER_REPLICA=$((WIGGLE_SESSION_CAP / rollout))
export WIGGLE_SERVERS_PER_ROLLOUT_NODE=$((8 * SESSIONS_PER_REPLICA))
export WIGGLE_HEAD_ROLLOUT_SLOTS=$((rollout - 8))
export WIGGLE_HEAD_SERVERS=$((WIGGLE_HEAD_ROLLOUT_SLOTS * SESSIONS_PER_REPLICA))
export WAIT_HEAD_TIMEOUT_S=${WAIT_HEAD_TIMEOUT_S:-1800} WAIT_NODES_TIMEOUT_S=${WAIT_NODES_TIMEOUT_S:-1800}
export RL_START_RAY=0
unset RAY_ADDRESS
export RUN_ROOT=${WIGGLE_V2_RUN_ROOT:-/job_data/wiggle2click/rl300_v2_credit_e4_2x8_${trainer}t_${rollout}r_val400}
export RL_RUN_DIR="$RUN_ROOT/rl_phase_b1_v2_credit_e4_300steps"
if [[ "$NODE_RANK" == 0 ]]; then
  export NODE_ROLE=trainer
  [[ ! -e "$RUN_ROOT" ]] || { echo "Output already exists: $RUN_ROOT" >&2; exit 1; }
else
  export NODE_ROLE=rollout
fi
echo "V2_FRESH_E4 rank=$NODE_RANK role=$NODE_ROLE trainer=$trainer rollout=$rollout cap=$WIGGLE_SESSION_CAP val400_step=0 train=1..300"
cmd=(bash "$package/run-replay.sh" trainer.resume_mode=disable "${ray_args[@]}")
if [[ "$NODE_ROLE" == trainer ]]; then
  exec python3 -u "$package/guard-rl.py" "${cmd[@]}"
fi
exec "${cmd[@]}"
