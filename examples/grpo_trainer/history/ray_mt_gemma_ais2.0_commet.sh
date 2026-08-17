#!/usr/bin/env bash
set -euxo pipefail

# AIS/Ray cluster launcher for the COMET reward rollout-server training script.
# Start it on every node with WORLD_SIZE/RANK/MASTER_ADDR/MASTER_PORT provided
# by the platform, just like ray_mt_gemma_ais2.0.sh.

source /home/work/mahaibo_data/miniconda3/bin/activate
conda activate verl_cu129

export SETUPTOOLS_USE_DISTUTILS=${SETUPTOOLS_USE_DISTUTILS:-local}

SCRIPT_DIR="/home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer"

export MODEL_PATH=${MODEL_PATH:-/home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/trainmodel/v4.2_rag_2b}
export GRPO_DATA_DIR=${GRPO_DATA_DIR:-/home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/traindatacode/grpo/grpo4.0}
export DATA_DIR=${GRPO_DATA_DIR}
export REWARD_PATH=${REWARD_PATH:-/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_my_en_commet.py}
export REWARD_NAME=${REWARD_NAME:-compute_score}

export RM_URL=${RM_URL:-http://10.67.48.90:8910/score}
export RM_TIMEOUT=${RM_TIMEOUT:-120}
export BLEU_WEIGHT=${BLEU_WEIGHT:-0.5}
export COMMET_WEIGHT=${COMMET_WEIGHT:-0.5}
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}

export WANDB_API_KEY=${WANDB_API_KEY:-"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"}

# Training and rollout placement. Keep the same split as the previous AIS setup.
export TRAIN_NNODES=${TRAIN_NNODES:-4}
export TRAIN_GPUS_PER_NODE=${TRAIN_GPUS_PER_NODE:-1}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
export ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-1}

: "${WORLD_SIZE:?WORLD_SIZE must be set}"
: "${RANK:?RANK must be set}"
: "${MASTER_ADDR:?MASTER_ADDR must be set}"
: "${MASTER_PORT:?MASTER_PORT must be set}"

RAY_PORT="${RAY_PORT:-6379}"
CLUSTER_READY_TIMEOUT_SEC="${CLUSTER_READY_TIMEOUT_SEC:-600}"
OBJ_STORE_MEM="${OBJ_STORE_MEM:-$((512 * 1024 * 1024))}"
RAY_INCLUDE_DASHBOARD="${RAY_INCLUDE_DASHBOARD:-True}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
RAY_DISABLE_USAGE_STATS="${RAY_DISABLE_USAGE_STATS:-True}"

log() {
  echo "$(date '+%F %T') [run_ais_commet][rank=${RANK}] $*"
}

dump_ray_logs() {
  log "==== Ray startup diagnostics from /tmp/ray/session_latest/logs ===="
  local log_dir="/tmp/ray/session_latest/logs"
  if [ ! -d "${log_dir}" ]; then
    log "Ray log dir not found: ${log_dir}"
    return 0
  fi

  for log_file in \
    gcs_server.err gcs_server.out \
    raylet.err raylet.out \
    dashboard.err dashboard.log \
    monitor.err monitor.log; do
    if [ -f "${log_dir}/${log_file}" ]; then
      log "---- tail -n 80 ${log_file} ----"
      tail -n 80 "${log_dir}/${log_file}" || true
    fi
  done
}

log "WORLD_SIZE=${WORLD_SIZE}, RANK=${RANK}, MASTER_ADDR=${MASTER_ADDR}, MASTER_PORT=${MASTER_PORT}"
log "RAY_PORT=${RAY_PORT}, OBJ_STORE_MEM=$((OBJ_STORE_MEM / 1024 / 1024))MB"
log "SETUPTOOLS_USE_DISTUTILS=${SETUPTOOLS_USE_DISTUTILS}"
log "RM_URL=${RM_URL}, RM_TIMEOUT=${RM_TIMEOUT}"
log "GRPO_DATA_DIR=${GRPO_DATA_DIR}"
log "RAY_INCLUDE_DASHBOARD=${RAY_INCLUDE_DASHBOARD}, RAY_DISABLE_USAGE_STATS=${RAY_DISABLE_USAGE_STATS}"
log "Python: $(which python3), Ray: $(which ray)"

log "==== Node diagnostics ===="
log "HOSTNAME=$(hostname || echo 'unknown')"
free -h || true
nvidia-smi || true
ray --version || true

wait_for_ray_gpus() {
  local expected="$1"
  local timeout="${CLUSTER_READY_TIMEOUT_SEC}"
  local start_ts
  start_ts="$(date +%s)"

  log "Waiting for Ray cluster GPUs >= ${expected} (timeout: ${timeout}s) ..."

  while true; do
    local now_ts
    now_ts="$(date +%s)"
    local elapsed=$((now_ts - start_ts))
    if [ "${elapsed}" -gt "${timeout}" ]; then
      log "ERROR: Timeout (${elapsed}s) waiting for ${expected} GPUs."
      return 1
    fi

    set +e
    local num_gpus
    num_gpus="$(python3 -c "
import ray
ray.init(address='auto', namespace='_cluster_check', ignore_reinit_error=True, log_to_driver=False)
print(int(ray.cluster_resources().get('GPU', 0)))
" 2>/dev/null)"
    local rc=$?
    set -e

    if [ "${rc}" -ne 0 ] || [ -z "${num_gpus}" ]; then
      log "Ray not ready yet, retry in 10s ... (elapsed=${elapsed}s)"
      sleep 10
      continue
    fi

    num_gpus="$(echo "${num_gpus}" | tr -d '[:space:]')"
    log "Cluster GPUs: ${num_gpus} / ${expected} (elapsed=${elapsed}s)"

    if [ "${num_gpus}" -ge "${expected}" ]; then
      log "Cluster GPU count reached ${num_gpus}, ready to train."
      return 0
    fi

    sleep 10
  done
}

ray stop --force 2>/dev/null || true
sleep 2

if [ "${RANK}" -eq 0 ]; then
  log "Starting Ray HEAD on ${MASTER_ADDR}:${RAY_PORT}"

  RAY_START_ARGS=(
    --head
    --node-ip-address="${MASTER_ADDR}"
    --port="${RAY_PORT}"
    --include-dashboard="${RAY_INCLUDE_DASHBOARD}"
    --object-store-memory="${OBJ_STORE_MEM}"
  )

  if [ "${RAY_INCLUDE_DASHBOARD}" = "True" ] || [ "${RAY_INCLUDE_DASHBOARD}" = "true" ] || [ "${RAY_INCLUDE_DASHBOARD}" = "1" ]; then
    RAY_START_ARGS+=(
      --dashboard-host=0.0.0.0
      --dashboard-port="${RAY_DASHBOARD_PORT}"
    )
  fi

  if [ "${RAY_DISABLE_USAGE_STATS}" = "True" ] || [ "${RAY_DISABLE_USAGE_STATS}" = "true" ] || [ "${RAY_DISABLE_USAGE_STATS}" = "1" ]; then
    RAY_START_ARGS+=(--disable-usage-stats)
  fi

  if ! ray start "${RAY_START_ARGS[@]}"; then
    log "ERROR: Ray HEAD failed to start."
    dump_ray_logs
    exit 1
  fi

  export RAY_ADDRESS="${MASTER_ADDR}:${RAY_PORT}"

  wait_for_ray_gpus "${WORLD_SIZE}" || {
    log "Cluster did not become ready, aborting."
    exit 1
  }

  log "===== Launching ray_mt_gemma_2b_multi_full_rollout_server_commet.sh ====="
  cd /home/work/mahaibo_data/git_project/verl/verl
  # bash "${SCRIPT_DIR}/ray_mt_gemma_2b_multi_full_rollout_server_commet.sh" "$@"
  bash "${SCRIPT_DIR}/ray_mt_gemma_2b_multi_full_rollout_server_commet_lora.sh" "$@"
  train_exit_code=$?
  log "Training finished with exit code: ${train_exit_code}"

  log "Training done. Keeping process alive for log collection ..."
  tail -f /dev/null
else
  log "Starting Ray WORKER, joining ${MASTER_ADDR}:${RAY_PORT}"

  sleep 10

  RAY_WORKER_START_ARGS=(
    --address="${MASTER_ADDR}:${RAY_PORT}"
    --object-store-memory="${OBJ_STORE_MEM}"
  )

  if [ "${RAY_DISABLE_USAGE_STATS}" = "True" ] || [ "${RAY_DISABLE_USAGE_STATS}" = "true" ] || [ "${RAY_DISABLE_USAGE_STATS}" = "1" ]; then
    RAY_WORKER_START_ARGS+=(--disable-usage-stats)
  fi

  if ! ray start "${RAY_WORKER_START_ARGS[@]}"; then
    log "ERROR: Ray WORKER failed to start."
    dump_ray_logs
    exit 1
  fi

  export RAY_ADDRESS="${MASTER_ADDR}:${RAY_PORT}"

  log "Worker joined cluster. Entering keep-alive loop."
  while true; do
    ray status 2>/dev/null || log "ray status check failed, will retry ..."
    sleep 60
  done
fi
