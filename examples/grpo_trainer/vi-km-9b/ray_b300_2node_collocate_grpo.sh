#!/usr/bin/env bash
#
# Two-node / two-B300 full-parameter GRPO, using VERL hybrid-engine
# colocation. Actor update, reference log-prob and vLLM rollout reuse the
# same two GPUs in different phases, rather than reserving GPUs per role.
#
# Run this file ON THE RAY HEAD only. It submits a Ray Job and returns the job
# id immediately; it does not start a local torchrun process.
#
# Prerequisites on *both* Ray nodes:
#   1. The same VERL source tree and verl_cu129 environment exist at the
#      absolute paths below (or override VERL_ROOT / VERL_PYTHON).
#   2. MODEL_PATH and GRPO_DATA_DIR exist at the same absolute paths. They may
#      be local replicas or an NFS mount; they need not be a shared filesystem.
#   3. Ray was started with the same Python/Ray version as VERL_PYTHON.
#
# The defaults are throughput-oriented for two B300 MIG 7g profiles (about
# 269 GiB visible per GPU) and 512-token prompt + 512-token response. vLLM is
# kept resident by default to avoid a full rollout-weight CPU/GPU round trip
# at every GRPO step. Keep ROLLOUT_N=8 for stronger per-prompt group-relative
# advantage estimates; reducing it is faster
# but changes the method.

set -euo pipefail

VERL_ROOT="${VERL_ROOT:-/home/work/audio_sg16_data1/MT/haibo/GRPO/verl/verl}"
VERL_PYTHON="${VERL_PYTHON:-/home/work/audio_sg16_data1/MT/conda/envs/verl_cu129/bin/python}"
RAY_CLI="${RAY_CLI:-/home/work/audio_sg16_data1/MT/conda/envs/verl_cu129/bin/ray}"
RAY_ADDRESS="${RAY_ADDRESS:-http://127.0.0.1:8265}"
SCRIPT_PATH="${VERL_ROOT}/examples/grpo_trainer/vi-km-9b/$(basename "$0")"

MODEL_PATH="${MODEL_PATH:-/home/work/audio_sg16_data1/MT/haibo/GRPO/model/vi-km-9b-1.0}"
GRPO_DATA_DIR="${GRPO_DATA_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/train_data/grpo1.0}"
REWARD_PATH="${REWARD_PATH:-${VERL_ROOT}/verl/utils/reward_score/mt_bpo_br_id_commet3.0_dvao.py}"
REWARD_NAME="${REWARD_NAME:-compute_score}"
MUST_GT_INPUT_PATH="${MUST_GT_INPUT_PATH:-${VERL_ROOT}/examples/grpo_trainer/vi-km-9b/vi_km_must_gt.txt}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/output/vi-km-9b-1.0/grpo1.0/b300_2node_collocate}"

# The two GPUs form one FSDP2 data-parallel group. hybrid_engine=True makes
# rollout/ref/actor colocated in that group; do not declare separate rollout
# or reference pools for this launcher.
TRAIN_NNODES="${TRAIN_NNODES:-2}"
TRAIN_GPUS_PER_NODE="${TRAIN_GPUS_PER_NODE:-1}"

# Throughput-oriented training settings. 1,024 global prompts x 8 completions
# produces 8,192 samples per GRPO step. PPO_MINI_BATCH_SIZE is global: with
# two data-parallel GPUs it becomes 512 samples per GPU. B300 memory headroom is
# large, so defaults prefer fewer/larger micro-batches for throughput.
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1024}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-1024}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1024}"
# Gradient checkpointing is off by default on B300 because the 269 GiB MIG
# profile has enough headroom, and disabling recomputation improves actor
# update throughput. Re-enable only if actor update OOMs.
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-1048576}"
REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-1048576}"
ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1024}"

MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
ROLLOUT_N="${ROLLOUT_N:-8}"
# 0.30 is about 81 GiB of a 269 GiB MIG profile. For this 9B model and the
# measured short-sequence dataset it covers weights, KV cache and CUDA graph
# overhead without starving the resident actor/ref/optimizer state.
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.90}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-1048576}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-2048}"
ROLLOUT_AGENT_NUM_WORKERS="${ROLLOUT_AGENT_NUM_WORKERS:-8}"
ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-True}"
FREE_CACHE_ENGINE="${FREE_CACHE_ENGINE:-True}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-False}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
ACTOR_LR="${ACTOR_LR:-1e-6}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-2}"

# Fewer checkpoints/validations reduce non-training time. TEST_FREQ is set
# above the expected ~788 steps for two epochs, so validation does not delay
# the main run. Override it when an in-training validation curve is required.
SAVE_FREQ="${SAVE_FREQ:-400}"
TEST_FREQ="${TEST_FREQ:-999999}"
REWARD_NUM_WORKERS="${REWARD_NUM_WORKERS:-12}"

# Original reward-service endpoints. Override these if this cluster uses
# different service addresses. The reward file itself controls which rewards
# are enabled; its current defaults include XCOMET and DVAO.
RM_URL="${RM_URL:-http://10.67.48.196:8910/score}"
XCOMET_URL="${XCOMET_URL:-http://10.67.48.195:8910/score}"
XCOMET_BATCH_SIZE="${XCOMET_BATCH_SIZE:-1024}"
XCOMET_BATCH_WAIT_MS="${XCOMET_BATCH_WAIT_MS:-20}"
XCOMET_BATCH_QUEUE_SIZE="${XCOMET_BATCH_QUEUE_SIZE:-2048}"
LANGUAGE_DETECT_URL="${LANGUAGE_DETECT_URL:-http://api.mt.shopee.io/language/translate/v3/detection/detect}"
LANGUAGE_REWARD_ENABLED="${LANGUAGE_REWARD_ENABLED:-False}"

export PYTHONPATH="${VERL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export TORCH_NCCL_AVOID_RECORD_STREAMS="${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# B300/MIG reports sm_103a. Triton 3.4 bundled ptxas is CUDA 12.8 and does
# not recognize that target, while the system CUDA 12.9 ptxas does. Eager mode
# also avoids vLLM's torch.compile/cudagraph path that triggered the failure.
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export VERL_ROOT VERL_PYTHON MODEL_PATH GRPO_DATA_DIR REWARD_PATH REWARD_NAME MUST_GT_INPUT_PATH OUTPUT_DIR
export TRAIN_NNODES TRAIN_GPUS_PER_NODE TRAIN_BATCH_SIZE PPO_MINI_BATCH_SIZE PPO_MICRO_BATCH_SIZE_PER_GPU
export PPO_MAX_TOKEN_LEN_PER_GPU REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU
export MAX_PROMPT_LENGTH MAX_RESPONSE_LENGTH ROLLOUT_N ROLLOUT_GPU_MEMORY_UTILIZATION
export ROLLOUT_MAX_NUM_BATCHED_TOKENS ROLLOUT_MAX_NUM_SEQS ROLLOUT_AGENT_NUM_WORKERS ROLLOUT_ENFORCE_EAGER FREE_CACHE_ENGINE GRADIENT_CHECKPOINTING
export ATTN_IMPLEMENTATION ACTOR_LR TOTAL_EPOCHS SAVE_FREQ TEST_FREQ
export REWARD_NUM_WORKERS RM_URL XCOMET_URL XCOMET_BATCH_SIZE XCOMET_BATCH_WAIT_MS XCOMET_BATCH_QUEUE_SIZE LANGUAGE_DETECT_URL LANGUAGE_REWARD_ENABLED

log() {
  echo "$(date '+%F %T') [b300-2node-collocate] $*"
}

require_path() {
  local path="$1"
  if [[ ! -e "${path}" ]]; then
    echo "Required path does not exist: ${path}" >&2
    exit 1
  fi
}

run_training() {
  require_path "${VERL_ROOT}"
  require_path "${MODEL_PATH}"
  require_path "${GRPO_DATA_DIR}/train.parquet"
  require_path "${GRPO_DATA_DIR}/test.parquet"
  require_path "${REWARD_PATH}"
  require_path "${MUST_GT_INPUT_PATH}"

  mkdir -p "${OUTPUT_DIR}"
  cd "${VERL_ROOT}"

  exec "${VERL_PYTHON}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${GRPO_DATA_DIR}/train.parquet" \
    data.val_files="${GRPO_DATA_DIR}/test.parquet" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    +actor_rollout_ref.model.override_config.attn_implementation="${ATTN_IMPLEMENTATION}" \
    actor_rollout_ref.model.enable_gradient_checkpointing="${GRADIENT_CHECKPOINTING}" \
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR}" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
    actor_rollout_ref.rollout.enforce_eager="${ROLLOUT_ENFORCE_EAGER}" \
    actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" \
    actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_NUM_SEQS}" \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.agent.num_workers="${ROLLOUT_AGENT_NUM_WORKERS}" \
    actor_rollout_ref.rollout.free_cache_engine="${FREE_CACHE_ENGINE}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
    trainer.val_before_train=False \
    trainer.critic_warmup=0 \
    trainer.resume_mode=disable \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    'trainer.logger=["console"]' \
    trainer.project_name=verl_grpo_vi_km \
    trainer.experiment_name=vi_km_9b_b300_2node_collocate \
    reward.num_workers="${REWARD_NUM_WORKERS}" \
    reward.custom_reward_function.path="${REWARD_PATH}" \
    reward.custom_reward_function.name="${REWARD_NAME}" \
    +reward.custom_reward_function.reward_kwargs.rm_url="${RM_URL}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_url="${XCOMET_URL}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_batch_size="${XCOMET_BATCH_SIZE}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_batch_wait_ms="${XCOMET_BATCH_WAIT_MS}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_batch_queue_size="${XCOMET_BATCH_QUEUE_SIZE}" \
    +reward.custom_reward_function.reward_kwargs.language_detect_url="${LANGUAGE_DETECT_URL}" \
    +reward.custom_reward_function.reward_kwargs.language_reward_enabled="${LANGUAGE_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.must_gt_input_path="${MUST_GT_INPUT_PATH}" \
    trainer.nnodes="${TRAIN_NNODES}" \
    trainer.n_gpus_per_node="${TRAIN_GPUS_PER_NODE}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.total_epochs="${TOTAL_EPOCHS}"
}

if [[ "${1:-}" == "--run-in-ray-job" ]]; then
  run_training
fi

require_path "${VERL_PYTHON}"
require_path "${RAY_CLI}"
require_path "${SCRIPT_PATH}"
require_path "${MODEL_PATH}"
require_path "${GRPO_DATA_DIR}/train.parquet"
require_path "${GRPO_DATA_DIR}/test.parquet"
require_path "${REWARD_PATH}"
require_path "${MUST_GT_INPUT_PATH}"

# Only pass non-secret runtime environment values to Ray. Do not put tokens or
# passwords in this JSON: Ray stores job metadata and worker environments.
RUNTIME_ENV_JSON="$(${VERL_PYTHON} - <<'PY'
import json
import os

keys = [
    "VERL_ROOT", "VERL_PYTHON", "MODEL_PATH", "GRPO_DATA_DIR", "REWARD_PATH",
    "REWARD_NAME", "MUST_GT_INPUT_PATH", "OUTPUT_DIR", "TRAIN_NNODES",
    "TRAIN_GPUS_PER_NODE", "TRAIN_BATCH_SIZE", "PPO_MINI_BATCH_SIZE",
    "PPO_MICRO_BATCH_SIZE_PER_GPU", "PPO_MAX_TOKEN_LEN_PER_GPU",
    "REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU", "ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU",
    "MAX_PROMPT_LENGTH", "MAX_RESPONSE_LENGTH", "ROLLOUT_N",
    "ROLLOUT_GPU_MEMORY_UTILIZATION", "ROLLOUT_MAX_NUM_BATCHED_TOKENS",
    "ROLLOUT_MAX_NUM_SEQS", "ROLLOUT_AGENT_NUM_WORKERS", "ROLLOUT_ENFORCE_EAGER", "FREE_CACHE_ENGINE", "GRADIENT_CHECKPOINTING",
    "ACTOR_LR", "TOTAL_EPOCHS", "SAVE_FREQ", "TEST_FREQ", "ATTN_IMPLEMENTATION",
    "REWARD_NUM_WORKERS", "RM_URL", "XCOMET_URL", "XCOMET_BATCH_SIZE", "XCOMET_BATCH_WAIT_MS",
    "XCOMET_BATCH_QUEUE_SIZE", "LANGUAGE_DETECT_URL", "LANGUAGE_REWARD_ENABLED",
    "PYTHONPATH", "TOKENIZERS_PARALLELISM", "TORCH_NCCL_AVOID_RECORD_STREAMS",
    "CUDA_DEVICE_MAX_CONNECTIONS", "NCCL_ASYNC_ERROR_HANDLING", "NCCL_DEBUG",
    "TRITON_PTXAS_PATH", "HYDRA_FULL_ERROR",
]
env_vars = {key: os.environ[key] for key in keys if key in os.environ}
for key in ("NCCL_SOCKET_IFNAME", "NCCL_IB_HCA"):
    if os.environ.get(key):
        env_vars[key] = os.environ[key]
print(json.dumps({"env_vars": env_vars}))
PY
)"

log "submitting collocated GRPO job to ${RAY_ADDRESS}"
log "resources: ${TRAIN_NNODES} nodes x ${TRAIN_GPUS_PER_NODE} GPU; model=${MODEL_PATH}"
"${RAY_CLI}" job submit \
  --address="${RAY_ADDRESS}" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  --no-wait \
  -- bash "${SCRIPT_PATH}" --run-in-ray-job
