#!/usr/bin/env bash
# Use the same strict finish-reason transport on the trainer and the rollout pod.
ensure_planner_transport() {
  local root=$1 mode=$2 planner_transport_patch
  local VERL_SRC=$root/3rdparty/verl/src
  planner_transport_patch=$root/3rdparty/verl/patches/0054-preserve-planner-finish-reason.patch
  if [ -f "$planner_transport_patch" ] && ! git -C "$VERL_SRC" apply --reverse --check "$planner_transport_patch" 2>/dev/null; then
    # Apply the bridge's registered extension to an isolated, clean staged verl checkout.
    if [ -n "$(git -C "$VERL_SRC" status --porcelain)" ]; then
      echo "Refusing to apply the Planner finish-reason patch to a dirty verl checkout" >&2
      return 1
    fi
    git -C "$VERL_SRC" apply --check "$planner_transport_patch"
    git -C "$VERL_SRC" -c user.name='Wiggle2Click bridge' -c user.email='wiggle2click@localhost' \
      am --keep-non-patch "$planner_transport_patch"
  fi
  if [ "$mode" = strict ] && [ ! -f "$planner_transport_patch" ]; then
    echo "Strict Planner requires the updated PEAR bridge in the isolated runtime" >&2
    return 1
  fi
}
