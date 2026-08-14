#!/usr/bin/env bash
set -euxo pipefail

# ============================================================
# 激活 conda 环境（所有节点都需要）
# WORLD_SIZE=16 RANK=0 MASTER_ADDR=192.168.1.100 MASTER_PORT=29500 bash /home/work/mahaibo_data/git_project/verl/run_ais.sh
# WORLD_SIZE=$WORLD_SIZE RANK=$RANK MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT bash /home/work/mahaibo_data/git_project/verl/run_ais.sh
# ============================================================
source /home/work/mahaibo_data/miniconda3/bin/activate
conda activate verl_cu129
SCRIPT_DIR="/home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer"

export MODEL_PATH=/home/work/mahaibo_data/model/gemmax2/v4.2_2b_rag
export DATA_DIR=/home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/traindatacode/grpo/grpo2.0
export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_my_en.py
export REWARD_NAME=compute_score
export WANDB_API_KEY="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"

# 训练：1个节点 x 1 GPU
export TRAIN_NNODES=4
export TRAIN_GPUS_PER_NODE=1
# 推理：1个节点 x 1 GPU
export ROLLOUT_NNODES=1
export ROLLOUT_GPUS_PER_NODE=1

# SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ============================================================
# 环境变量检查（实验平台必须注入这些变量）
# ============================================================
: "${WORLD_SIZE:?WORLD_SIZE must be set}"
: "${RANK:?RANK must be set}"
: "${MASTER_ADDR:?MASTER_ADDR must be set}"
: "${MASTER_PORT:?MASTER_PORT must be set}"

# ============================================================
# 可选配置（可通过环境变量覆盖）
# ============================================================
RAY_PORT="${RAY_PORT:-6379}"
CLUSTER_READY_TIMEOUT_SEC="${CLUSTER_READY_TIMEOUT_SEC:-600}"
OBJ_STORE_MEM="${OBJ_STORE_MEM:-$((512 * 1024 * 1024))}"

# ============================================================
# 日志函数
# ============================================================
log() {
  echo "$(date '+%F %T') [run_ais][rank=${RANK}] $*"
}

log "WORLD_SIZE=${WORLD_SIZE}, RANK=${RANK}, MASTER_ADDR=${MASTER_ADDR}, MASTER_PORT=${MASTER_PORT}"
log "RAY_PORT=${RAY_PORT}, OBJ_STORE_MEM=$((OBJ_STORE_MEM / 1024 / 1024))MB"
log "Python: $(which python3), Ray: $(which ray)"

# ============================================================
# 节点诊断信息
# ============================================================
log "==== Node diagnostics ===="
log "HOSTNAME=$(hostname || echo 'unknown')"
free -h || true
nvidia-smi || true
ray --version || true

# ============================================================
# 等待 Ray 集群 GPU 就绪
# ============================================================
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
import ray, os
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

# ============================================================
# 清理旧的 Ray 进程
# ============================================================
ray stop --force 2>/dev/null || true
sleep 2

# ============================================================
# 启动 Ray
# ============================================================
if [ "${RANK}" -eq 0 ]; then
  # ---- 主节点：启动 Ray Head ----
  log "Starting Ray HEAD on ${MASTER_ADDR}:${RAY_PORT}"

  ray start \
    --head \
    --node-ip-address="${MASTER_ADDR}" \
    --port="${RAY_PORT}" \
    --include-dashboard=True \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265 \
    --object-store-memory="${OBJ_STORE_MEM}"

  export RAY_ADDRESS="${MASTER_ADDR}:${RAY_PORT}"

  # 等待所有节点的 GPU 加入集群
  wait_for_ray_gpus "${WORLD_SIZE}" || {
    log "Cluster did not become ready, aborting."
    exit 1
  }

  # 启动训练
  log "===== Launching ray_mt_gemma_9b_multi.sh ====="
  cd /home/work/mahaibo_data/git_project/verl/verl
  bash "${SCRIPT_DIR}/ray_mt_gemma_2b_multi_full_rollout_server.sh" "$@"
  train_exit_code=$?
  log "Training finished with exit code: ${train_exit_code}"

  # 训练结束后保持进程存活，防止平台回收节点导致日志丢失
  log "Training finished. Stopping Ray and exiting ..."
  ray stop --force 2>/dev/null || true
  exit ${train_exit_code}

else
  # ---- 工作节点：加入 Ray 集群 ----
  log "Starting Ray WORKER, joining ${MASTER_ADDR}:${RAY_PORT}"

  sleep 10

  ray start \
    --address="${MASTER_ADDR}:${RAY_PORT}" \
    --object-store-memory="${OBJ_STORE_MEM}"

  export RAY_ADDRESS="${MASTER_ADDR}:${RAY_PORT}"

  # 保持存活 + 定期打印状态
  log "Worker joined cluster. Waiting for training to finish ..."
  fail_count=0
  while true; do
      if ray status 2>/dev/null; then
          fail_count=0
      else
          fail_count=$((fail_count + 1))
          log "ray status failed (${fail_count}/3), head may have stopped ..."
          if [ "${fail_count}" -ge 3 ]; then
              log "Ray head unreachable. Stopping worker and exiting."
              ray stop --force 2>/dev/null || true
              exit 0
          fi
      fi
      sleep 30
  done
fi













