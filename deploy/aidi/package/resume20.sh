#!/usr/bin/env bash
set -euo pipefail
package=${WORKING_PATH:?}
if [[ -f "$package/cluster.env" ]]; then
  source "$package/cluster.env"
fi
unset RESUME_FROM RESET_OPTIMIZER WIGGLE_STAGE_SEQUENCE DRY_RUN
unset WIGGLE_V2_FRESH_2X8
source "$package/v2-common.sh"
export RUN_ROOT=/job_data/wiggle2click/rl300_v2_credit_from_step20_replay_val400
export RL_RUN_DIR="$RUN_ROOT/rl_phase_b1_v2_credit_from_step20_300steps"
export RESUME_FROM="${WIGGLE_RESUME_STEP20:?Set the path to global_step_20}"
test ! -e "$RUN_ROOT"
python3 "$package/verify-step20.py" "$RESUME_FROM"
echo "RL_RESUME step=20 executor=V1 credit=V2 val400_first=1 reference=SFT4500_E4 train=21..300"
exec python3 -u "$package/guard-rl.py" bash "$package/run-replay.sh" "${ray_args[@]}"
