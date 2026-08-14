#!/usr/bin/env bash
set -euxo pipefail

# AIS/Ray cluster launcher for vi-km 9B full-parameter GRPO rollout-server mode without ref.
# Intended layout on AIS 1-GPU-per-node jobs:
#   actor trainer pool: 4 nodes x 1 GPU
#   reference pool:    disabled
#   vLLM rollout pool: 2 nodes x 1 GPU, two full-model vLLM replicas
#
# Start this script on every AIS node with WORLD_SIZE/RANK/MASTER_ADDR/MASTER_PORT
# provided by the platform.

source /home/work/mahaibo_data/miniconda3/bin/activate
conda activate verl_cu129

SCRIPT_DIR="/home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/vi-km-9b"
TRAIN_SCRIPT="${SCRIPT_DIR}/ray_mt_9b_full_rollout_no_ref_server.sh"
VERL_ROOT="/home/work/mahaibo_data/git_project/verl/verl"

export SETUPTOOLS_USE_DISTUTILS=${SETUPTOOLS_USE_DISTUTILS:-local}

# Keep defaults aligned with vi-km single_score_2b_lora.sh, except this script
# switches to full-parameter rollout-server training.
export MODEL_PATH=${MODEL_PATH:-/home/work/llm_model/haibo.ma/code/jupyter/AME-VI-KM-2.0/trainmodel/SFT/9b/v1.0}
export GRPO_DATA_DIR=${GRPO_DATA_DIR:-/home/work/llm_model/haibo.ma/code/jupyter/AME-VI-KM-2.0/traindatacode/grpo_make/grpo1.0}
export REWARD_PATH=${REWARD_PATH:-/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_br_id_commet3.0_dvao.py}
export REWARD_NAME=${REWARD_NAME:-compute_score}
export OUTPUT_DIR=${OUTPUT_DIR:-/home/work/mahaibo_data/git_project/verl/verl/model/ame/vi_km/9b/gemma/full_rollout_no_ref_grpo_lr5e5_bs512_gt2_save1000}

export RM_URL=${RM_URL:-http://10.67.48.196:8910/score}
export XCOMET_URL=${XCOMET_URL:-http://10.67.48.205:8910/score}
export LANGUAGE_DETECT_URL=${LANGUAGE_DETECT_URL:-http://api.mt.shopee.io/language/translate/v3/detection/detect}
export MUST_GT_INPUT_PATH=${MUST_GT_INPUT_PATH:-${SCRIPT_DIR}/vi_km_must_gt.txt}

export BLEU_REWARD=${BLEU_REWARD:-1}
export SPBLEU_REWARD=${SPBLEU_REWARD:-1}
export COMMET_REWARD=${COMMET_REWARD:-0}
export XCOMET_REWARD=${XCOMET_REWARD:-1}
export LENGTH_REWARD=${LENGTH_REWARD:-1}
export LANGE_DETECT_REWARD=${LANGE_DETECT_REWARD:-1}
export LLM_REWARD=${LLM_REWARD:-0}
export MUST_GT_REWARD=${MUST_GT_REWARD:-1}
export DVAO_REWARD=${DVAO_REWARD:-1}
export DVAO_MAX_WEIGHT_XCOMET=${DVAO_MAX_WEIGHT_XCOMET:-0.50}
export GT_INJECTION_FORCE_MUST_GT_INPUT=${GT_INJECTION_FORCE_MUST_GT_INPUT:-1}

export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-512}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-512}
export ACTOR_LR=${ACTOR_LR:-5e-5}
export SAVE_FREQ=${SAVE_FREQ:-1000}
export TEST_FREQ=${TEST_FREQ:-1000}

export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}
export REWARD_VERBOSE_LOG=${REWARD_VERBOSE_LOG:-0}
export REWARD_STEP_SUMMARY=${REWARD_STEP_SUMMARY:-1}
export ROLLOUT_SAMPLING_STRATEGY=${ROLLOUT_SAMPLING_STRATEGY:-native}

export WANDB_API_KEY=${WANDB_API_KEY:-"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"}

# Role resource defaults. AIS commonly exposes one GPU per worker node, so the
# default 6-GPU layout requests actor=4, ref=0, rollout=2 placement groups.
# If your AIS job uses one multi-GPU node, override TRAIN_NNODES=1 TRAIN_GPUS_PER_NODE=4
# and adjust REF_NNODES/REF_GPUS_PER_NODE/ROLLOUT_NNODES accordingly.
export TRAIN_NNODES=${TRAIN_NNODES:-4}
export TRAIN_GPUS_PER_NODE=${TRAIN_GPUS_PER_NODE:-1}
export REF_NNODES=${REF_NNODES:-0}
export REF_GPUS_PER_NODE=${REF_GPUS_PER_NODE:-1}
export REF_NUM_REPLICAS=${REF_NUM_REPLICAS:-1}
export REF_REPLICA_SIZE=${REF_REPLICA_SIZE:-0}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-2}
export ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-1}
export TOTAL_GPUS=${TOTAL_GPUS:-6}
export REQUIRED_ROLE_GPUS=$((TRAIN_NNODES * TRAIN_GPUS_PER_NODE + REF_NNODES * REF_GPUS_PER_NODE + ROLLOUT_NNODES * ROLLOUT_GPUS_PER_NODE))

# Each Ray node may expose only one GPU even when several such nodes are backed
# by the same physical machine. Add a shared custom resource per physical host
# so actor/ref placement groups can require a same-machine label.
export ROLE_SAME_HOST_AFFINITY=${ROLE_SAME_HOST_AFFINITY:-1}
export ROLE_SAME_HOST_AFFINITY_STRICT=${ROLE_SAME_HOST_AFFINITY_STRICT:-0}
export ROLE_AFFINITY_RESOURCE_PREFIX=${ROLE_AFFINITY_RESOURCE_PREFIX:-physical_host_}
export ROLE_ROLLOUT_FOLLOW_TRAINER_POOL=${ROLE_ROLLOUT_FOLLOW_TRAINER_POOL:-1}
export ROLE_ROLLOUT_AFFINITY_STRICT=${ROLE_ROLLOUT_AFFINITY_STRICT:-0}
export PHYSICAL_HOST_ID=${PHYSICAL_HOST_ID:-$(hostname || echo unknown)}
export RAY_PHYSICAL_HOST_RESOURCE="$(
  python3 - <<'PY'
import os
import re

prefix = os.environ.get("ROLE_AFFINITY_RESOURCE_PREFIX", "physical_host_")
host_id = os.environ.get("PHYSICAL_HOST_ID", "unknown")
safe_host_id = re.sub(r"[^A-Za-z0-9_]", "_", host_id).strip("_") or "unknown"
print(prefix + safe_host_id)
PY
)"
export RAY_NODE_RESOURCES_JSON=${RAY_NODE_RESOURCES_JSON:-"{\"${RAY_PHYSICAL_HOST_RESOURCE}\": 1}"}

: "${WORLD_SIZE:?WORLD_SIZE must be set}"
: "${RANK:?RANK must be set}"
: "${MASTER_ADDR:?MASTER_ADDR must be set}"
: "${MASTER_PORT:?MASTER_PORT must be set}"

export RAY_NNODES=${RAY_NNODES:-${WORLD_SIZE}}

detect_visible_gpus() {
  # nvidia-smi may show all physical GPUs on the host, while the process is
  # restricted by CUDA_VISIBLE_DEVICES. Ray validates against CUDA_VISIBLE_DEVICES,
  # so this must return the process-visible count, not the physical count.
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    if [ "${CUDA_VISIBLE_DEVICES}" = "-1" ] || [ "${CUDA_VISIBLE_DEVICES}" = "NoDevFiles" ]; then
      echo 0
      return 0
    fi
    python3 - <<'PY'
import os

value = os.environ.get("CUDA_VISIBLE_DEVICES", "")
items = [item.strip() for item in value.split(",") if item.strip()]
print(len(items))
PY
    return 0
  fi

  set +e
  local count
  count="$(python3 - <<'PY'
try:
    import torch
    print(torch.cuda.device_count())
except Exception:
    print(0)
PY
)"
  local rc=$?
  set -e
  if [ "${rc}" -ne 0 ] || [ -z "${count}" ]; then
    count=0
  fi
  echo "${count}" | tr -d '[:space:]'
}

VISIBLE_GPUS="$(detect_visible_gpus)"
export VISIBLE_GPUS

# If rank0 already sees all required GPUs, AIS gave us a single multi-GPU node
# even if WORLD_SIZE > 1. In that case, running extra Ray workers is unnecessary
# and can fail due platform service-port restrictions.
if [ -z "${RAY_SINGLE_NODE:-}" ]; then
  if [ "${VISIBLE_GPUS}" -ge "${REQUIRED_ROLE_GPUS}" ]; then
    export RAY_SINGLE_NODE=True
  else
    export RAY_SINGLE_NODE=False
  fi
fi

if [ "${RAY_SINGLE_NODE}" = "True" ] || [ "${RAY_SINGLE_NODE}" = "true" ] || [ "${RAY_SINGLE_NODE}" = "1" ]; then
  export RAY_NNODES=1
  export RAY_GPUS_PER_NODE=${RAY_GPUS_PER_NODE:-${REQUIRED_ROLE_GPUS}}
else
  export RAY_GPUS_PER_NODE=${RAY_GPUS_PER_NODE:-1}
fi

export CLUSTER_CAPACITY_GPUS=$((RAY_NNODES * RAY_GPUS_PER_NODE))
export EXPECTED_RAY_GPUS=${EXPECTED_RAY_GPUS:-${REQUIRED_ROLE_GPUS}}

# AIS normally guarantees MASTER_ADDR:MASTER_PORT connectivity across worker
# nodes. Some environments export RAY_PORT=6379 by default, but that port may
# not be reachable in AIS multi-container jobs. Prefer MASTER_PORT unless the
# legacy Ray port is explicitly requested.
if [ "${USE_LEGACY_RAY_PORT:-0}" = "1" ]; then
  RAY_PORT="${RAY_PORT:-6379}"
else
  RAY_PORT="${MASTER_PORT}"
fi
RAY_HEAD_ADDRESS="${RAY_HEAD_ADDRESS:-${MASTER_ADDR}}"
CLUSTER_READY_TIMEOUT_SEC="${CLUSTER_READY_TIMEOUT_SEC:-600}"
OBJ_STORE_MEM="${OBJ_STORE_MEM:-$((512 * 1024 * 1024))}"
RAY_INCLUDE_DASHBOARD="${RAY_INCLUDE_DASHBOARD:-False}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
RAY_DISABLE_USAGE_STATS="${RAY_DISABLE_USAGE_STATS:-True}"
WORKER_RAY_MISS_LIMIT="${WORKER_RAY_MISS_LIMIT:-5}"

log() {
  echo "$(date '+%F %T') [vi_km_ais_full_rollout][rank=${RANK}] $*"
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

check_head_port() {
  set +e
  python3 - "$RAY_HEAD_ADDRESS" "$RAY_PORT" <<'PY'
import socket
import sys

host, port = sys.argv[1], int(sys.argv[2])
try:
    ip = socket.gethostbyname(host)
except Exception as exc:
    print(f"DNS resolution failed for {host}: {exc}", flush=True)
    sys.exit(2)

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(5)
try:
    sock.connect((host, port))
except Exception as exc:
    print(f"TCP connect failed: {host}:{port} resolved_ip={ip} error={exc}", flush=True)
    sys.exit(1)
finally:
    sock.close()

print(f"TCP connect ok: {host}:{port} resolved_ip={ip}", flush=True)
PY
  local rc=$?
  set -e
  return "${rc}"
}

preflight_check() {
  for required_path in \
    "${TRAIN_SCRIPT}" \
    "${MODEL_PATH}" \
    "${GRPO_DATA_DIR}/train.parquet" \
    "${GRPO_DATA_DIR}/test.parquet" \
    "${REWARD_PATH}" \
    "${MUST_GT_INPUT_PATH}"; do
    if [ ! -e "${required_path}" ]; then
      log "ERROR: Required path does not exist: ${required_path}"
      exit 1
    fi
  done

  if [ "${CLUSTER_CAPACITY_GPUS}" -lt "${REQUIRED_ROLE_GPUS}" ]; then
    log "ERROR: Ray declared capacity ${CLUSTER_CAPACITY_GPUS} GPUs < required role GPUs=${REQUIRED_ROLE_GPUS}"
    log "Check AIS node count and RAY_GPUS_PER_NODE. For one-GPU nodes, use at least ${REQUIRED_ROLE_GPUS} nodes with RAY_GPUS_PER_NODE=1."
    exit 1
  fi

  if [ "${EXPECTED_RAY_GPUS}" -lt "${REQUIRED_ROLE_GPUS}" ]; then
    log "ERROR: EXPECTED_RAY_GPUS=${EXPECTED_RAY_GPUS} < required role GPUs=${REQUIRED_ROLE_GPUS}"
    exit 1
  fi
}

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

preflight_check

log "WORLD_SIZE=${WORLD_SIZE}, RANK=${RANK}, MASTER_ADDR=${MASTER_ADDR}, MASTER_PORT=${MASTER_PORT}"
log "RAY_HEAD_ADDRESS=${RAY_HEAD_ADDRESS}, RAY_PORT=${RAY_PORT}, OBJ_STORE_MEM=$((OBJ_STORE_MEM / 1024 / 1024))MB"
log "VISIBLE_GPUS=${VISIBLE_GPUS}, RAY_SINGLE_NODE=${RAY_SINGLE_NODE}"
log "RAY_NNODES=${RAY_NNODES}, RAY_GPUS_PER_NODE=${RAY_GPUS_PER_NODE}, CLUSTER_CAPACITY_GPUS=${CLUSTER_CAPACITY_GPUS}, EXPECTED_RAY_GPUS=${EXPECTED_RAY_GPUS}"
log "ROLE_SAME_HOST_AFFINITY=${ROLE_SAME_HOST_AFFINITY}, ROLE_SAME_HOST_AFFINITY_STRICT=${ROLE_SAME_HOST_AFFINITY_STRICT}, ROLE_ROLLOUT_FOLLOW_TRAINER_POOL=${ROLE_ROLLOUT_FOLLOW_TRAINER_POOL}, RAY_NODE_RESOURCES_JSON=${RAY_NODE_RESOURCES_JSON}"
log "Role GPUs: actor=${TRAIN_NNODES}x${TRAIN_GPUS_PER_NODE}, ref=${REF_NNODES}x${REF_GPUS_PER_NODE} replicas=${REF_NUM_REPLICAS}x${REF_REPLICA_SIZE}, rollout=${ROLLOUT_NNODES}x${ROLLOUT_GPUS_PER_NODE}"
log "MODEL_PATH=${MODEL_PATH}"
log "GRPO_DATA_DIR=${GRPO_DATA_DIR}"
log "REWARD_PATH=${REWARD_PATH}"
log "RM_URL=${RM_URL}"
log "RAY_INCLUDE_DASHBOARD=${RAY_INCLUDE_DASHBOARD}, RAY_DISABLE_USAGE_STATS=${RAY_DISABLE_USAGE_STATS}"
log "Python: $(which python3), Ray: $(which ray)"

log "==== Node diagnostics ===="
log "HOSTNAME=$(hostname || echo 'unknown')"
getent hosts "${MASTER_ADDR}" || true
getent hosts "${RAY_HEAD_ADDRESS}" || true
free -h || true
nvidia-smi || true
ray --version || true

if [ "${RANK}" -eq 0 ]; then
  ray stop --force 2>/dev/null || true
  sleep 2
fi

if [ "${RANK}" -ne 0 ]; then
  if [ "${RAY_SINGLE_NODE}" = "True" ] || [ "${RAY_SINGLE_NODE}" = "true" ] || [ "${RAY_SINGLE_NODE}" = "1" ]; then
    log "Single-node Ray mode is enabled. This non-head rank will not start a Ray worker."
    exit 0
  fi
fi

if [ "${RANK}" -eq 0 ]; then
  log "Starting Ray HEAD on ${RAY_HEAD_ADDRESS}:${RAY_PORT}"

  RAY_START_ARGS=(
    --head
    --node-ip-address="${RAY_HEAD_ADDRESS}"
    --port="${RAY_PORT}"
    --num-gpus="${RAY_GPUS_PER_NODE}"
    --resources="${RAY_NODE_RESOURCES_JSON}"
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

  export RAY_ADDRESS="${RAY_HEAD_ADDRESS}:${RAY_PORT}"

  wait_for_ray_gpus "${EXPECTED_RAY_GPUS}" || {
    log "Cluster did not become ready, aborting."
    dump_ray_logs
    exit 1
  }

  log "===== Launching ${TRAIN_SCRIPT} ====="
  cd "${VERL_ROOT}"
  set +e
  bash "${TRAIN_SCRIPT}" "$@"
  train_exit_code=$?
  set -e
  log "Training finished with exit code: ${train_exit_code}"

  log "Stopping Ray and exiting ..."
  ray stop --force || true
  exit "${train_exit_code}"
else
  log "Starting Ray WORKER, joining ${RAY_HEAD_ADDRESS}:${RAY_PORT}"

  start_ts="$(date +%s)"
  while true; do
    now_ts="$(date +%s)"
    elapsed=$((now_ts - start_ts))
    if [ "${elapsed}" -gt "${CLUSTER_READY_TIMEOUT_SEC}" ]; then
      log "ERROR: Ray head port is not reachable from this worker after ${elapsed}s."
      exit 1
    fi

    if check_head_port; then
      break
    fi

    log "Ray head port is not reachable yet, retry in 10s ... (elapsed=${elapsed}s)"
    sleep 10
  done

  RAY_WORKER_START_ARGS=(
    --address="${RAY_HEAD_ADDRESS}:${RAY_PORT}"
    --num-gpus="${RAY_GPUS_PER_NODE}"
    --resources="${RAY_NODE_RESOURCES_JSON}"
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

  export RAY_ADDRESS="${RAY_HEAD_ADDRESS}:${RAY_PORT}"

  log "Worker joined cluster. Waiting for head shutdown."
  ray_miss_count=0
  while true; do
    if ray status >/dev/null 2>&1; then
      ray_miss_count=0
    else
      ray_miss_count=$((ray_miss_count + 1))
      log "ray status check failed (${ray_miss_count}/${WORKER_RAY_MISS_LIMIT}); will retry ..."
      if [ "${ray_miss_count}" -ge "${WORKER_RAY_MISS_LIMIT}" ]; then
        log "Ray head is unavailable. Exiting worker monitor."
        exit 0
      fi
    fi
    sleep 60
  done
fi
