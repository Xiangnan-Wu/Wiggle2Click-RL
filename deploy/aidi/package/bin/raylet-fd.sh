#!/usr/bin/env bash
# Sourced by run.sh. Raise the limit in the parent of ray start, not only in ray.init.
raise_ray_nofile() {
  local before hard target
  before=$(ulimit -Sn)
  hard=$(ulimit -Hn)
  target=$hard
  if [[ "$hard" == unlimited ]] || (( hard > 1048576 )); then target=1048576; fi
  if (( target < 65536 )); then
    printf 'ERROR: Ray requires nofile >= 65536 for this workload; pod hard limit is %s\n' "$hard" >&2
    return 1
  fi
  if [[ "$before" != unlimited ]] && (( before < target )); then
    ulimit -Sn "$target" || return 1
  fi
  printf 'RAY_NOFILE before=%s soft=%s hard=%s\n' "$before" "$(ulimit -Sn)" "$hard"
}

raylet_fd_snapshot() {
  local pid soft hard used
  for pid in $(pgrep -u "$UID" -x raylet || true); do
    grep -zFq -- "--session_dir=$RAY_TMPDIR/session_" "/proc/$pid/cmdline" 2>/dev/null || continue
    read -r soft hard < <(awk '$1=="Max" && $2=="open" && $3=="files" {print $4,$5}' "/proc/$pid/limits" 2>/dev/null) || continue
    used=$(find "/proc/$pid/fd" -mindepth 1 -maxdepth 1 -printf . 2>/dev/null | wc -c) || continue
    printf '%s RAYLET_FD pid=%s used=%s soft=%s hard=%s\n' "$(date -Is)" "$pid" "$used" "$soft" "$hard"
    if [[ "$soft" != unlimited ]] && (( soft < 65536 || used * 5 >= soft * 4 )); then
      printf 'WARN: Raylet FD limit too low or at least 80%% used (pid=%s used=%s soft=%s)\n' "$pid" "$used" "$soft"
    fi
    return 0
  done
}
