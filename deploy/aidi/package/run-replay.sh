#!/usr/bin/env bash
# AIDI pod entry point; takes a completed SFT checkpoint, never submits a job.
set -euo pipefail
: "${WORKING_PATH:?set the unpacked AIDI package root}"
: "${AIDI_RL_INIT_MODEL:?set the completed SFT checkpoint}"
: "${RUN_ROOT:?set a fresh output directory}"
export WIGGLE_REPLAY_ENABLE=${WIGGLE_REPLAY_ENABLE:-1}
if [[ ${AIDI_RL_INIT_MODEL%/} == */epoch_4.0 ]]; then
  export WIGGLE_ROUND2_RESUME=1
  export RL_RUN_DIR=${RL_RUN_DIR:-$RUN_ROOT/rl_phase_b1_from_epoch_4.0_300steps}
fi
exec bash "$WORKING_PATH/run.sh" "$@"
