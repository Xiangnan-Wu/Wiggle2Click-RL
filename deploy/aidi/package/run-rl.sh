#!/usr/bin/env bash
set -euo pipefail

export AIDI_RL_INIT_MODEL="${AIDI_RL_INIT_MODEL:?Set the SFT reference path}"
export RUN_ROOT=/job_data/wiggle2click/wiggle_rl300_stateless_bdf253e_lr3e6_resume170_20261215
export RESUME_FROM="${RESUME_FROM:?Set the path to global_step_170}"
package=${WORKING_PATH:?AIDI did not set WORKING_PATH}
if [[ ${DRY_RUN:-0} != 1 ]]; then
  grep -Fxq 170 "${RESUME_FROM%/*}/latest_checkpointed_iteration.txt"
  checked=0
  while read -r size path; do
    file="$RESUME_FROM/$path"
    if [[ ! -s "$file" ]] || [[ $(stat -c %s "$file") != "$size" ]] || ! head -c 1 "$file" >/dev/null; then
      printf 'Resume checkpoint file missing, wrong size or unreadable: %s\n' "$file" >&2
      exit 1
    fi
    checked=$((checked + 1))
  done < "$package/resume170.sizes"
  [[ $checked == 27 ]]
  printf 'RL_RESUME_PREFLIGHT_OK step=170 files=%s\n' "$checked"
fi
