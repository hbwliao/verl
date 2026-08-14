#!/usr/bin/env bash
set -euxo pipefail

# AIS/Ray cluster launcher for en-other multi-node LoRA GRPO training.
# Start this script on every AIS node with WORLD_SIZE/RANK/MASTER_ADDR/MASTER_PORT
# provided by the platform.

source /home/work/mahaibo_data/miniconda3/bin/activate
conda activate verl_cu129

SCRIPT_DIR="/home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/en-other-task"

export SETUPTOOLS_USE_DISTUTILS=${SETUPTOOLS_USE_DISTUTILS:-local}

export MODEL_PATH=${MODEL_PATH:-/home/work/oym_data1/Multilingual/model/SFT/LMT-60-4B/data3.0}
export GRPO_DATA_DIR=${GRPO_DATA_DIR:-/home/work/llm_model/haibo.ma/code/jupyter/en-to-other/traindatacode/grpo_make/grpo_2.0}
export REWARD_PATH=${REWARD_PATH:-/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_br_id_commet3.0_dvao.py}
export REWARD_NAME=${REWARD_NAME:-compute_score}
export TRAIN_OUTPUT_DIR=${TRAIN_OUTPUT_DIR:-/home/work/mahaibo_data/git_project/verl/verl/model/bpo/en_other/2b/lmt_4b/grpo2.0_new_length_and_mqm_filter_data_2gpu}

export RM_URL=${RM_URL:-http://10.67.48.196:8910/score}
export RULE_WEIGHT=${RULE_WEIGHT:-0.7}
export RM_WEIGHT=${RM_WEIGHT:-0.3}
export RM_TIMEOUT=${RM_TIMEOUT:-120.0}
export RM_SCORE_SCALE=${RM_SCORE_SCALE:-minus_one_to_one}
export LANGUAGE_DETECT_URL=${LANGUAGE_DETECT_URL:-http://api.mt.shopee.io/language/translate/v3/detection/detect}
export LANGUAGE_TIMEOUT=${LANGUAGE_TIMEOUT:-8.0}
export LANGUAGE_MAX_RETRIES=${LANGUAGE_MAX_RETRIES:-1}
export LANGUAGE_RETRY_SLEEP=${LANGUAGE_RETRY_SLEEP:-0.8}
export LANGUAGE_MAX_CONCURRENCY=${LANGUAGE_MAX_CONCURRENCY:-8}
export LANGUAGE_BATCH_SIZE=${LANGUAGE_BATCH_SIZE:-64}
export LANGUAGE_BATCH_WAIT_MS=${LANGUAGE_BATCH_WAIT_MS:-30.0}
export LANGUAGE_QUEUE_SIZE=${LANGUAGE_QUEUE_SIZE:-8192}
export SHORT_TEXT_MAX_SRC_LEN=${SHORT_TEXT_MAX_SRC_LEN:-2}
export SHORT_TEXT_MAX_EXTRA_TOKENS=${SHORT_TEXT_MAX_EXTRA_TOKENS:-1}
export SHORT_TEXT_LENGTH_PENALTY=${SHORT_TEXT_LENGTH_PENALTY:--3.0}
export DISABLE_LANGUAGE_REWARD_FOR_SHORT_TEXT=${DISABLE_LANGUAGE_REWARD_FOR_SHORT_TEXT:-True}
export MUST_GT_INPUT_PATH=${MUST_GT_INPUT_PATH:-/home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/en-other-task/en_other_must_gt.txt}
export MUST_GT_REWARD_BONUS=${MUST_GT_REWARD_BONUS:-3.0}
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}
export REWARD_VERBOSE_LOG=${REWARD_VERBOSE_LOG:-0}
export REWARD_STEP_SUMMARY=${REWARD_STEP_SUMMARY:-1}
export ROLLOUT_SAMPLING_STRATEGY=${ROLLOUT_SAMPLING_STRATEGY:-native}
export BEAM_SEARCH_TEMPERATURE=${BEAM_SEARCH_TEMPERATURE:-0.0}
export BEAM_SEARCH_LENGTH_PENALTY=${BEAM_SEARCH_LENGTH_PENALTY:-1.0}
export BEAM_SEARCH_IGNORE_EOS=${BEAM_SEARCH_IGNORE_EOS:-False}
export BEAM_SEARCH_INCLUDE_STOP_STR=${BEAM_SEARCH_INCLUDE_STOP_STR:-False}
export LLM_MAX_WORKERS=${LLM_MAX_WORKERS:-64}
export LLM_VALIDATION_MAX_WORKERS=${LLM_VALIDATION_MAX_WORKERS:-64}
export LLM_VALIDATION_SAMPLE_RATIO=${LLM_VALIDATION_SAMPLE_RATIO:-0.3}
export LLM_VALIDATION_MAX_SAMPLES=${LLM_VALIDATION_MAX_SAMPLES:-3000}

export WANDB_API_KEY=${WANDB_API_KEY:-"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"}

: "${WORLD_SIZE:?WORLD_SIZE must be set}"
: "${RANK:?RANK must be set}"
: "${MASTER_ADDR:?MASTER_ADDR must be set}"
: "${MASTER_PORT:?MASTER_PORT must be set}"

export TRAIN_NNODES=${TRAIN_NNODES:-${WORLD_SIZE}}
export TOTAL_GPUS=${TOTAL_GPUS:-2}

if [ -z "${TRAIN_GPUS_PER_NODE:-}" ]; then
  if [ $((TOTAL_GPUS % TRAIN_NNODES)) -ne 0 ]; then
    echo "TOTAL_GPUS=${TOTAL_GPUS} must be divisible by TRAIN_NNODES=${TRAIN_NNODES}; set TRAIN_GPUS_PER_NODE explicitly." >&2
    exit 1
  fi
  export TRAIN_GPUS_PER_NODE=$((TOTAL_GPUS / TRAIN_NNODES))
fi

export EXPECTED_RAY_GPUS=$((TRAIN_NNODES * TRAIN_GPUS_PER_NODE))

RAY_PORT="${RAY_PORT:-6379}"
CLUSTER_READY_TIMEOUT_SEC="${CLUSTER_READY_TIMEOUT_SEC:-600}"
OBJ_STORE_MEM="${OBJ_STORE_MEM:-$((512 * 1024 * 1024))}"
RAY_INCLUDE_DASHBOARD="${RAY_INCLUDE_DASHBOARD:-False}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
RAY_DISABLE_USAGE_STATS="${RAY_DISABLE_USAGE_STATS:-True}"
WORKER_RAY_MISS_LIMIT="${WORKER_RAY_MISS_LIMIT:-5}"

log() {
  echo "$(date '+%F %T') [en_other_ais][rank=${RANK}] $*"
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
log "TRAIN_NNODES=${TRAIN_NNODES}, TRAIN_GPUS_PER_NODE=${TRAIN_GPUS_PER_NODE}, EXPECTED_RAY_GPUS=${EXPECTED_RAY_GPUS}"
log "MODEL_PATH=${MODEL_PATH}"
log "GRPO_DATA_DIR=${GRPO_DATA_DIR}"
log "TRAIN_OUTPUT_DIR=${TRAIN_OUTPUT_DIR}"
log "RM_URL=${RM_URL}, RM_TIMEOUT=${RM_TIMEOUT}"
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
    --num-gpus="${TRAIN_GPUS_PER_NODE}"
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

  wait_for_ray_gpus "${EXPECTED_RAY_GPUS}" || {
    log "Cluster did not become ready, aborting."
    dump_ray_logs
    exit 1
  }

  log "===== Launching ray_mt_2b_multi_lora.sh ====="
  cd /home/work/mahaibo_data/git_project/verl/verl
  set +e
  bash "${SCRIPT_DIR}/ray_mt_2b_multi_lora.sh" "$@"
  train_exit_code=$?
  set -e
  log "Training finished with exit code: ${train_exit_code}"

  log "Stopping Ray and exiting ..."
  ray stop --force || true
  exit "${train_exit_code}"
else
  log "Starting Ray WORKER, joining ${MASTER_ADDR}:${RAY_PORT}"

  sleep 10

  RAY_WORKER_START_ARGS=(
    --address="${MASTER_ADDR}:${RAY_PORT}"
    --num-gpus="${TRAIN_GPUS_PER_NODE}"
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

  log "Worker joined cluster. Waiting for head shutdown."
  ray_miss_count=0
  while true; do
    if ray status >/dev/null 2>&1; then
      ray_miss_count=0
    else
      ray_miss_count=$((ray_miss_count + 1))
      log "ray status check failed (${ray_miss_count}/${WORKER_RAY_MISS_LIMIT}); will retry ..."
      if [ "${ray_miss_count}" -ge "${WORKER_RAY_MISS_LIMIT}" ]; then
        log "Ray head is unavailable. Stopping worker and exiting."
        ray stop --force || true
        exit 0
      fi
    fi
    sleep 60
  done
fi
