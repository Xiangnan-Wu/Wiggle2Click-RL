#!/usr/bin/env bash
set -euo pipefail
export WIGGLE_REPLAY_ENABLE=${WIGGLE_REPLAY_ENABLE:-1}
exec bash "$(dirname "$0")/run_8xb300.sh" "$@"
