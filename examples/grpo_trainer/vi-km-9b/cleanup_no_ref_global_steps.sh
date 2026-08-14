#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/home/work/mahaibo_data/git_project/verl/verl/model/ame/vi_km/9b/gemma/full_rollout_no_ref_grpo1.0}
KEEP_LAST=${KEEP_LAST:-2}
INTERVAL_SECONDS=${INTERVAL_SECONDS:-3600}
DURATION_SECONDS=${DURATION_SECONDS:-604800}
DRY_RUN=${DRY_RUN:-0}
LOG_FILE=${LOG_FILE:-"${ROOT_DIR}/cleanup_global_steps.log"}
PID_FILE=${PID_FILE:-"${ROOT_DIR}/cleanup_global_steps.pid"}
LOCK_FILE=${LOCK_FILE:-"${ROOT_DIR}/cleanup_global_steps.lock"}

EXPECTED_ROOT="/home/work/mahaibo_data/git_project/verl/verl/model/ame/vi_km/9b/gemma/full_rollout_no_ref_grpo1.0"

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*" >> "${LOG_FILE}"
}

validate_config() {
  if [ "${ROOT_DIR}" != "${EXPECTED_ROOT}" ]; then
    echo "Refusing to run outside expected ROOT_DIR: ${ROOT_DIR}" >&2
    exit 1
  fi
  if [ ! -d "${ROOT_DIR}" ]; then
    echo "ROOT_DIR does not exist: ${ROOT_DIR}" >&2
    exit 1
  fi
  if ! [[ "${KEEP_LAST}" =~ ^[0-9]+$ ]] || [ "${KEEP_LAST}" -lt 1 ]; then
    echo "KEEP_LAST must be a positive integer: ${KEEP_LAST}" >&2
    exit 1
  fi
  if ! [[ "${INTERVAL_SECONDS}" =~ ^[0-9]+$ ]] || [ "${INTERVAL_SECONDS}" -lt 1 ]; then
    echo "INTERVAL_SECONDS must be a positive integer: ${INTERVAL_SECONDS}" >&2
    exit 1
  fi
  if ! [[ "${DURATION_SECONDS}" =~ ^[0-9]+$ ]] || [ "${DURATION_SECONDS}" -lt 1 ]; then
    echo "DURATION_SECONDS must be a positive integer: ${DURATION_SECONDS}" >&2
    exit 1
  fi
}

list_global_step_dirs() {
  find "${ROOT_DIR}" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' -printf '%f\t%p\n' |
    awk -F '\t' '$1 ~ /^global_step_[0-9]+$/ {
      step=$1
      sub(/^global_step_/, "", step)
      print step "\t" $2
    }' |
    sort -n
}

cleanup_once() {
  mapfile -t entries < <(list_global_step_dirs)
  local total=${#entries[@]}

  if [ "${total}" -le "${KEEP_LAST}" ]; then
    log "No cleanup needed: found ${total} global_step dirs, keep_last=${KEEP_LAST}"
    return 0
  fi

  local delete_count=$((total - KEEP_LAST))
  log "Found ${total} global_step dirs, deleting oldest ${delete_count}, keeping latest ${KEEP_LAST}"

  local i entry dir base
  for ((i = 0; i < delete_count; i++)); do
    entry=${entries[$i]}
    dir=${entry#*$'\t'}
    base=$(basename "${dir}")

    if [ "$(dirname "${dir}")" != "${ROOT_DIR}" ] || ! [[ "${base}" =~ ^global_step_[0-9]+$ ]]; then
      log "Skip unsafe path: ${dir}"
      continue
    fi

    if [ "${DRY_RUN}" = "1" ]; then
      log "[dry-run] would delete: ${dir}"
    else
      log "Deleting: ${dir}"
      rm -rf -- "${dir}"
    fi
  done
}

main() {
  validate_config

  exec 9>"${LOCK_FILE}"
  if ! flock -n 9; then
    echo "Another cleanup process is already running: ${LOCK_FILE}" >&2
    exit 1
  fi

  echo "$$" > "${PID_FILE}"
  trap 'log "Cleanup interrupted"; rm -f "${PID_FILE}"' INT TERM HUP
  trap 'rm -f "${PID_FILE}"' EXIT

  local start_ts now_ts elapsed
  start_ts=$(date +%s)
  log "Cleanup started: root=${ROOT_DIR}, keep_last=${KEEP_LAST}, interval=${INTERVAL_SECONDS}s, duration=${DURATION_SECONDS}s, dry_run=${DRY_RUN}"

  while true; do
    cleanup_once
    now_ts=$(date +%s)
    elapsed=$((now_ts - start_ts))
    if [ "${elapsed}" -ge "${DURATION_SECONDS}" ]; then
      log "Cleanup finished after ${elapsed}s"
      break
    fi
    sleep "${INTERVAL_SECONDS}"
  done
}

main "$@"
