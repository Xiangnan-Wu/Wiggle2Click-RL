#!/usr/bin/env bash
set -euo pipefail
package=${WORKING_PATH:?}
if [[ -f "$package/cluster.env" ]]; then
  source "$package/cluster.env"
fi
unset RESUME_FROM RESET_OPTIMIZER WIGGLE_STAGE_SEQUENCE DRY_RUN
export AIDI_RL_INIT_MODEL="${AIDI_RL_INIT_MODEL:?Set AIDI_RL_INIT_MODEL in the job environment or cluster.env}"
export RUN_ROOT=/job_data/wiggle2click/rl300_sft4500_e4_replay_val400
export WIGGLE_VAL400=1
export RL_RUN_DIR="$RUN_ROOT/rl_phase_b1_from_epoch_4.0_300steps"
export WIGGLE_REPLAY_ENABLE=1 WIGGLE_REPLAY_INTERVAL=1 WIGGLE_REPLAY_GLOBAL_BATCH=16
export WIGGLE_REPLAY_MIX=4,4,4,4 WIGGLE_REPLAY_COEF=0.01 WIGGLE_REPLAY_SEED=42
export WIGGLE_REPLAY_DATA_ROOT="${WIGGLE_REPLAY_DATA_ROOT:?Set WIGGLE_REPLAY_DATA_ROOT in the job environment or cluster.env}"
export WIGGLE_JOINT_GROUNDER=1 WIGGLE_STATELESS_PLANNER=1

sft=${AIDI_RL_INIT_MODEL%/*}
python3 -u "$package/wait_sft.py" "$sft"
grep -Fxq 'step=9116 epoch=4.0 tag=epoch_4.0' "$AIDI_RL_INIT_MODEL/SFT_DONE.txt"
test ! -e "$RUN_ROOT"
echo "RL_INPUT_VERIFIED epoch=4.0 step=9116 replay=16x0.01"
exec python3 -u "$package/guard-rl.py" bash "$package/run-replay.sh" trainer.resume_mode=disable
