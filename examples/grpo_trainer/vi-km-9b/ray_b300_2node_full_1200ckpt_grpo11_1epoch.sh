#!/usr/bin/env bash
#
# Two-node / two-GPU VERL full-parameter GRPO training.
# Base model: /home/work/audio_sg16_data1/MT/haibo/GRPO/model/1200-ckpt
# Data:       /home/work/audio_sg16_data1/MT/haibo/GRPO/train_data/AME/grpo1.1
#
# Run on Ray head only. It submits a Ray job through the dashboard endpoint.

set -euo pipefail

VERL_ROOT="${VERL_ROOT:-/home/work/audio_sg16_data1/MT/haibo/GRPO/verl/verl}"
VERL_PYTHON="${VERL_PYTHON:-/home/work/audio_sg16_data1/MT/conda/envs/verl_cu129/bin/python}"
RAY_CLI="${RAY_CLI:-/home/work/audio_sg16_data1/MT/conda/envs/verl_cu129/bin/ray}"
RAY_ADDRESS="${RAY_ADDRESS:-http://127.0.0.1:8265}"
SCRIPT_PATH="${VERL_ROOT}/examples/grpo_trainer/vi-km-9b/$(basename "$0")"

MODEL_PATH="${MODEL_PATH:-/home/work/audio_sg16_data1/MT/haibo/GRPO/model/1200-ckpt}"
GRPO_DATA_DIR="${GRPO_DATA_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/train_data/AME/grpo1.1}"
REWARD_PATH="${REWARD_PATH:-${VERL_ROOT}/verl/utils/reward_score/mt_bpo_br_id_commet3.0_dvao.py}"
REWARD_NAME="${REWARD_NAME:-compute_score}"
MUST_GT_INPUT_PATH="${MUST_GT_INPUT_PATH:-${VERL_ROOT}/examples/grpo_trainer/vi-km-9b/vi_km_must_gt.txt}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/output/1200-ckpt/grpo1.1/verl_full_b300_2node_bs128_tok14336_1epoch}"
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-}"

TRAIN_NNODES="${TRAIN_NNODES:-2}"
TRAIN_GPUS_PER_NODE="${TRAIN_GPUS_PER_NODE:-1}"

# User requirement: global training batch and PPO mini-batch stay at 1024.
# With two data-parallel GPUs this is effectively 512 prompts/GPU per update.
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-128}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-4}"
DATA_SHUFFLE="${DATA_SHUFFLE:-True}"

# Conservative actor/logprob forward settings for Gemma2 full-param training.
# Previous 128/262144 with eager attention crashed in old-logprob computation.
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-4}"
ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-14336}"
REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-16384}"

MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
ROLLOUT_N="${ROLLOUT_N:-8}"

# Keep vLLM resident but avoid starving full-parameter actor/ref/logprob on the
# same GPU. Raise only after the first stable run.
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.30}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-262144}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-1024}"
ROLLOUT_AGENT_NUM_WORKERS="${ROLLOUT_AGENT_NUM_WORKERS:-8}"
ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-True}"
FREE_CACHE_ENGINE="${FREE_CACHE_ENGINE:-True}"

GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-False}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
ACTOR_LR="${ACTOR_LR:-1e-6}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-full_1200ckpt_grpo11_b300_2node_bs128_tok14336_1epoch}"

SAVE_FREQ="${SAVE_FREQ:-70}"
MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-2}"
TEST_FREQ="${TEST_FREQ:--1}"
REWARD_NUM_WORKERS="${REWARD_NUM_WORKERS:-12}"

RM_URL="${RM_URL:-http://10.67.48.196:8910/score}"
XCOMET_URL="${XCOMET_URL:-http://10.67.48.142:8910/score}"
XCOMET_BATCH_SIZE="${XCOMET_BATCH_SIZE:-1024}"
XCOMET_BATCH_WAIT_MS="${XCOMET_BATCH_WAIT_MS:-20}"
XCOMET_BATCH_QUEUE_SIZE="${XCOMET_BATCH_QUEUE_SIZE:-2048}"
LANGUAGE_DETECT_URL="${LANGUAGE_DETECT_URL:-http://api.mt.shopee.io/language/translate/v3/detection/detect}"
BLEU_REWARD_ENABLED="${BLEU_REWARD_ENABLED:-True}"
SPBLEU_REWARD_ENABLED="${SPBLEU_REWARD_ENABLED:-True}"
FORCE_SPBLEU="${FORCE_SPBLEU:-False}"
XCOMET_REWARD_ENABLED="${XCOMET_REWARD_ENABLED:-True}"
LENGTH_REWARD_ENABLED="${LENGTH_REWARD_ENABLED:-True}"
SOURCE_LENGTH_REWARD_ENABLED="${SOURCE_LENGTH_REWARD_ENABLED:-False}"
SOURCE_LENGTH_TOKENIZER_PATH="${SOURCE_LENGTH_TOKENIZER_PATH:-${MODEL_PATH}}"
SOURCE_LENGTH_GOOD_MIN_RATIO="${SOURCE_LENGTH_GOOD_MIN_RATIO:-1.40}"
SOURCE_LENGTH_GOOD_MAX_RATIO="${SOURCE_LENGTH_GOOD_MAX_RATIO:-6.00}"
SOURCE_LENGTH_SOFT_MIN_RATIO="${SOURCE_LENGTH_SOFT_MIN_RATIO:-0.90}"
SOURCE_LENGTH_SOFT_MAX_RATIO="${SOURCE_LENGTH_SOFT_MAX_RATIO:-8.00}"
SOURCE_LENGTH_HARD_MIN_RATIO="${SOURCE_LENGTH_HARD_MIN_RATIO:-0.50}"
SOURCE_LENGTH_HARD_MAX_RATIO="${SOURCE_LENGTH_HARD_MAX_RATIO:-10.00}"
LANGUAGE_REWARD_ENABLED="${LANGUAGE_REWARD_ENABLED:-False}"
LLM_REWARD_ENABLED="${LLM_REWARD_ENABLED:-False}"
TYPE_REWARD_ENABLED="${TYPE_REWARD_ENABLED:-False}"
MUST_GT_REWARD_ENABLED="${MUST_GT_REWARD_ENABLED:-True}"
DVAO_REWARD_ENABLED="${DVAO_REWARD_ENABLED:-True}"
TYPE_WEIGHT="${TYPE_WEIGHT:-0.25}"
TYPE_LABELS="${TYPE_LABELS:-餐饮,其他}"
TYPE_REWARD_BONUS="${TYPE_REWARD_BONUS:-3.0}"
TYPE_MAX_WORKERS="${TYPE_MAX_WORKERS:-8}"
TYPE_MODEL="${TYPE_MODEL:-${COMPASS_MODEL:-compass-max}}"
TYPE_BASE_URL="${TYPE_BASE_URL:-${COMPASS_BASE_URL:-https://compass.llm.shopee.io/compass-api/v1}}"
TYPE_API_KEY="${TYPE_API_KEY:-${COMPASS_API_KEY:-}}"
TYPE_RATE_LIMIT_PER_MINUTE="${TYPE_RATE_LIMIT_PER_MINUTE:-900}"
TYPE_MAX_TOKENS="${TYPE_MAX_TOKENS:-512}"
RAG_LLM_REWARD_ENABLED="${RAG_LLM_REWARD_ENABLED:-False}"
RAG_LLM_WEIGHT="${RAG_LLM_WEIGHT:-0.25}"
RAG_LLM_MODEL="${RAG_LLM_MODEL:-${COMPASS_MODEL:-compass-max}}"
RAG_LLM_BASE_URL="${RAG_LLM_BASE_URL:-${COMPASS_BASE_URL:-https://compass.llm.shopee.io/compass-api/v1}}"
RAG_LLM_API_KEY="${RAG_LLM_API_KEY:-${COMPASS_API_KEY:-}}"
RAG_LLM_MAX_WORKERS="${RAG_LLM_MAX_WORKERS:-8}"
RAG_LLM_DIMENSION_MAX_WORKERS="${RAG_LLM_DIMENSION_MAX_WORKERS:-6}"
RAG_LLM_RATE_LIMIT_PER_MINUTE="${RAG_LLM_RATE_LIMIT_PER_MINUTE:-900}"
RAG_LLM_TIMEOUT="${RAG_LLM_TIMEOUT:-45}"
RAG_LLM_MAX_RETRIES="${RAG_LLM_MAX_RETRIES:-1}"
RAG_LLM_MAX_TOKENS="${RAG_LLM_MAX_TOKENS:-2048}"
RAG_LLM_MAX_EXAMPLES="${RAG_LLM_MAX_EXAMPLES:-6}"
RAG_LLM_DIMENSIONS="${RAG_LLM_DIMENSIONS:-example_pattern_adherence,terminology_consistency,no_over_copying,sentence_function_preservation,example_grounded_adequacy,example_aware_pairwise_preference}"
RAG_LLM_DIMENSION_WEIGHTS="${RAG_LLM_DIMENSION_WEIGHTS:-example_pattern_adherence:1,terminology_consistency:1,no_over_copying:1,sentence_function_preservation:1,example_grounded_adequacy:1,example_aware_pairwise_preference:1}"
GT_INJECTION_FORCE_MUST_GT_INPUT="${GT_INJECTION_FORCE_MUST_GT_INPUT:-True}"
GT_INJECTION_DUPLICATE_RESPONSE="${GT_INJECTION_DUPLICATE_RESPONSE:-True}"

export PYTHONPATH="${VERL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export TORCH_NCCL_AVOID_RECORD_STREAMS="${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

export VERL_ROOT VERL_PYTHON MODEL_PATH GRPO_DATA_DIR REWARD_PATH REWARD_NAME MUST_GT_INPUT_PATH OUTPUT_DIR
export TRAIN_NNODES TRAIN_GPUS_PER_NODE TRAIN_BATCH_SIZE PPO_MINI_BATCH_SIZE PPO_MICRO_BATCH_SIZE_PER_GPU VAL_MAX_SAMPLES DATA_SHUFFLE
export ROLLOUT_DATA_DIR
export PPO_MAX_TOKEN_LEN_PER_GPU REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU
export MAX_PROMPT_LENGTH MAX_RESPONSE_LENGTH ROLLOUT_N ROLLOUT_GPU_MEMORY_UTILIZATION
export ROLLOUT_MAX_NUM_BATCHED_TOKENS ROLLOUT_MAX_NUM_SEQS ROLLOUT_AGENT_NUM_WORKERS ROLLOUT_ENFORCE_EAGER FREE_CACHE_ENGINE
export GRADIENT_CHECKPOINTING ATTN_IMPLEMENTATION ACTOR_LR TOTAL_EPOCHS EXPERIMENT_NAME SAVE_FREQ MAX_ACTOR_CKPT_TO_KEEP TEST_FREQ
export REWARD_NUM_WORKERS RM_URL XCOMET_URL XCOMET_BATCH_SIZE XCOMET_BATCH_WAIT_MS XCOMET_BATCH_QUEUE_SIZE
export LANGUAGE_DETECT_URL BLEU_REWARD_ENABLED SPBLEU_REWARD_ENABLED FORCE_SPBLEU XCOMET_REWARD_ENABLED LENGTH_REWARD_ENABLED
export SOURCE_LENGTH_REWARD_ENABLED SOURCE_LENGTH_GOOD_MIN_RATIO SOURCE_LENGTH_GOOD_MAX_RATIO SOURCE_LENGTH_SOFT_MIN_RATIO
export SOURCE_LENGTH_SOFT_MAX_RATIO SOURCE_LENGTH_HARD_MIN_RATIO SOURCE_LENGTH_HARD_MAX_RATIO
export LANGUAGE_REWARD_ENABLED LLM_REWARD_ENABLED MUST_GT_REWARD_ENABLED DVAO_REWARD_ENABLED
export TYPE_REWARD_ENABLED TYPE_WEIGHT TYPE_LABELS TYPE_REWARD_BONUS TYPE_MAX_WORKERS TYPE_MODEL TYPE_BASE_URL TYPE_API_KEY
export TYPE_RATE_LIMIT_PER_MINUTE TYPE_MAX_TOKENS
export RAG_LLM_REWARD_ENABLED RAG_LLM_WEIGHT RAG_LLM_MODEL RAG_LLM_BASE_URL RAG_LLM_API_KEY RAG_LLM_MAX_WORKERS
export RAG_LLM_DIMENSION_MAX_WORKERS RAG_LLM_RATE_LIMIT_PER_MINUTE RAG_LLM_TIMEOUT RAG_LLM_MAX_RETRIES RAG_LLM_MAX_TOKENS RAG_LLM_MAX_EXAMPLES
export RAG_LLM_DIMENSIONS RAG_LLM_DIMENSION_WEIGHTS GT_INJECTION_FORCE_MUST_GT_INPUT GT_INJECTION_DUPLICATE_RESPONSE

log() {
  echo "$(date '+%F %T') [verl-full-1200ckpt-grpo1.1] $*"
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
  if [[ -n "${ROLLOUT_DATA_DIR}" ]]; then
    mkdir -p "${ROLLOUT_DATA_DIR}"
  fi
  cd "${VERL_ROOT}"

  exec "${VERL_PYTHON}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${GRPO_DATA_DIR}/train.parquet" \
    data.val_files="${GRPO_DATA_DIR}/test.parquet" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.val_max_samples="${VAL_MAX_SAMPLES}" \
    data.shuffle="${DATA_SHUFFLE}" \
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
    trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}" \
    'trainer.logger=["console"]' \
    trainer.project_name=verl_grpo_vi_km \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    reward.num_workers="${REWARD_NUM_WORKERS}" \
    reward.custom_reward_function.path="${REWARD_PATH}" \
    reward.custom_reward_function.name="${REWARD_NAME}" \
    +reward.custom_reward_function.reward_kwargs.rm_url="${RM_URL}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_url="${XCOMET_URL}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_batch_size="${XCOMET_BATCH_SIZE}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_batch_wait_ms="${XCOMET_BATCH_WAIT_MS}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_batch_queue_size="${XCOMET_BATCH_QUEUE_SIZE}" \
    +reward.custom_reward_function.reward_kwargs.language_detect_url="${LANGUAGE_DETECT_URL}" \
    +reward.custom_reward_function.reward_kwargs.bleu_reward="${BLEU_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.spbleu_reward="${SPBLEU_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.force_spbleu="${FORCE_SPBLEU}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_reward="${XCOMET_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.length_reward="${LENGTH_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.source_length_reward="${SOURCE_LENGTH_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.source_length_tokenizer_path="${SOURCE_LENGTH_TOKENIZER_PATH}" \
    +reward.custom_reward_function.reward_kwargs.source_length_good_min_ratio="${SOURCE_LENGTH_GOOD_MIN_RATIO}" \
    +reward.custom_reward_function.reward_kwargs.source_length_good_max_ratio="${SOURCE_LENGTH_GOOD_MAX_RATIO}" \
    +reward.custom_reward_function.reward_kwargs.source_length_soft_min_ratio="${SOURCE_LENGTH_SOFT_MIN_RATIO}" \
    +reward.custom_reward_function.reward_kwargs.source_length_soft_max_ratio="${SOURCE_LENGTH_SOFT_MAX_RATIO}" \
    +reward.custom_reward_function.reward_kwargs.source_length_hard_min_ratio="${SOURCE_LENGTH_HARD_MIN_RATIO}" \
    +reward.custom_reward_function.reward_kwargs.source_length_hard_max_ratio="${SOURCE_LENGTH_HARD_MAX_RATIO}" \
    +reward.custom_reward_function.reward_kwargs.language_reward_enabled="${LANGUAGE_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.language_reward="${LANGUAGE_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.llm_reward="${LLM_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.must_gt_reward="${MUST_GT_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.dvao_reward="${DVAO_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.must_gt_input_path="${MUST_GT_INPUT_PATH}" \
    +reward.custom_reward_function.reward_kwargs.type_reward="${TYPE_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.type_weight="${TYPE_WEIGHT}" \
    "+reward.custom_reward_function.reward_kwargs.type_labels=\"${TYPE_LABELS}\"" \
    +reward.custom_reward_function.reward_kwargs.type_reward_bonus="${TYPE_REWARD_BONUS}" \
    +reward.custom_reward_function.reward_kwargs.type_max_workers="${TYPE_MAX_WORKERS}" \
    +reward.custom_reward_function.reward_kwargs.type_model="${TYPE_MODEL}" \
    +reward.custom_reward_function.reward_kwargs.type_base_url="${TYPE_BASE_URL}" \
    +reward.custom_reward_function.reward_kwargs.type_api_key="${TYPE_API_KEY}" \
    +reward.custom_reward_function.reward_kwargs.type_rate_limit_per_minute="${TYPE_RATE_LIMIT_PER_MINUTE}" \
    +reward.custom_reward_function.reward_kwargs.type_max_tokens="${TYPE_MAX_TOKENS}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_reward="${RAG_LLM_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_weight="${RAG_LLM_WEIGHT}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_model="${RAG_LLM_MODEL}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_base_url="${RAG_LLM_BASE_URL}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_api_key="${RAG_LLM_API_KEY}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_max_workers="${RAG_LLM_MAX_WORKERS}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_dimension_max_workers="${RAG_LLM_DIMENSION_MAX_WORKERS}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_rate_limit_per_minute="${RAG_LLM_RATE_LIMIT_PER_MINUTE}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_timeout="${RAG_LLM_TIMEOUT}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_max_retries="${RAG_LLM_MAX_RETRIES}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_max_tokens="${RAG_LLM_MAX_TOKENS}" \
    +reward.custom_reward_function.reward_kwargs.rag_llm_max_examples="${RAG_LLM_MAX_EXAMPLES}" \
    "+reward.custom_reward_function.reward_kwargs.rag_llm_dimensions=\"${RAG_LLM_DIMENSIONS}\"" \
    "+reward.custom_reward_function.reward_kwargs.rag_llm_dimension_weights=\"${RAG_LLM_DIMENSION_WEIGHTS}\"" \
    +gt_injection.force_must_gt_input="${GT_INJECTION_FORCE_MUST_GT_INPUT}" \
    +gt_injection.duplicate_response="${GT_INJECTION_DUPLICATE_RESPONSE}" \
    trainer.nnodes="${TRAIN_NNODES}" \
    trainer.n_gpus_per_node="${TRAIN_GPUS_PER_NODE}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.max_actor_ckpt_to_keep="${MAX_ACTOR_CKPT_TO_KEEP}" \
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

RUNTIME_ENV_JSON="$("${VERL_PYTHON}" - <<'PY'
import json
import os

keys = [
    "VERL_ROOT", "VERL_PYTHON", "MODEL_PATH", "GRPO_DATA_DIR", "REWARD_PATH",
    "REWARD_NAME", "MUST_GT_INPUT_PATH", "OUTPUT_DIR", "ROLLOUT_DATA_DIR", "TRAIN_NNODES",
    "TRAIN_GPUS_PER_NODE", "TRAIN_BATCH_SIZE", "PPO_MINI_BATCH_SIZE", "VAL_MAX_SAMPLES",
    "DATA_SHUFFLE",
    "PPO_MICRO_BATCH_SIZE_PER_GPU", "PPO_MAX_TOKEN_LEN_PER_GPU",
    "REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU", "ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU",
    "MAX_PROMPT_LENGTH", "MAX_RESPONSE_LENGTH", "ROLLOUT_N",
    "ROLLOUT_GPU_MEMORY_UTILIZATION", "ROLLOUT_MAX_NUM_BATCHED_TOKENS",
    "ROLLOUT_MAX_NUM_SEQS", "ROLLOUT_AGENT_NUM_WORKERS", "ROLLOUT_ENFORCE_EAGER", "FREE_CACHE_ENGINE",
    "GRADIENT_CHECKPOINTING", "ATTN_IMPLEMENTATION", "ACTOR_LR", "TOTAL_EPOCHS", "EXPERIMENT_NAME", "SAVE_FREQ", "MAX_ACTOR_CKPT_TO_KEEP", "TEST_FREQ",
    "REWARD_NUM_WORKERS", "RM_URL", "XCOMET_URL", "XCOMET_BATCH_SIZE", "XCOMET_BATCH_WAIT_MS",
    "XCOMET_BATCH_QUEUE_SIZE", "LANGUAGE_DETECT_URL", "BLEU_REWARD_ENABLED", "SPBLEU_REWARD_ENABLED",
    "FORCE_SPBLEU", "XCOMET_REWARD_ENABLED", "LENGTH_REWARD_ENABLED", "LANGUAGE_REWARD_ENABLED",
    "SOURCE_LENGTH_REWARD_ENABLED", "SOURCE_LENGTH_GOOD_MIN_RATIO", "SOURCE_LENGTH_GOOD_MAX_RATIO",
    "SOURCE_LENGTH_SOFT_MIN_RATIO", "SOURCE_LENGTH_SOFT_MAX_RATIO", "SOURCE_LENGTH_HARD_MIN_RATIO",
    "SOURCE_LENGTH_HARD_MAX_RATIO",
    "LLM_REWARD_ENABLED", "MUST_GT_REWARD_ENABLED", "DVAO_REWARD_ENABLED",
    "TYPE_REWARD_ENABLED", "TYPE_WEIGHT", "TYPE_LABELS", "TYPE_REWARD_BONUS", "TYPE_MAX_WORKERS",
    "TYPE_MODEL", "TYPE_BASE_URL", "TYPE_API_KEY", "TYPE_RATE_LIMIT_PER_MINUTE", "TYPE_MAX_TOKENS",
    "RAG_LLM_REWARD_ENABLED", "RAG_LLM_WEIGHT", "RAG_LLM_MODEL", "RAG_LLM_BASE_URL", "RAG_LLM_API_KEY",
    "RAG_LLM_MAX_WORKERS", "RAG_LLM_DIMENSION_MAX_WORKERS", "RAG_LLM_RATE_LIMIT_PER_MINUTE", "RAG_LLM_TIMEOUT", "RAG_LLM_MAX_RETRIES",
    "RAG_LLM_MAX_TOKENS", "RAG_LLM_MAX_EXAMPLES", "RAG_LLM_DIMENSIONS", "RAG_LLM_DIMENSION_WEIGHTS",
    "GT_INJECTION_FORCE_MUST_GT_INPUT", "GT_INJECTION_DUPLICATE_RESPONSE",
    "PYTHONPATH", "TOKENIZERS_PARALLELISM", "TORCH_NCCL_AVOID_RECORD_STREAMS", "TORCH_NCCL_ASYNC_ERROR_HANDLING",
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

log "submitting Ray job to ${RAY_ADDRESS}"
log "resources=${TRAIN_NNODES}x${TRAIN_GPUS_PER_NODE}GPU model=${MODEL_PATH} data=${GRPO_DATA_DIR} output=${OUTPUT_DIR}"
log "batch: train=${TRAIN_BATCH_SIZE} ppo_mini=${PPO_MINI_BATCH_SIZE} ppo_micro_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} rollout_logprob_micro_per_gpu=${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU} rollout_n=${ROLLOUT_N} epochs=${TOTAL_EPOCHS}"
log "save: save_freq=${SAVE_FREQ} max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP} rollout_data_dir=${ROLLOUT_DATA_DIR:-<disabled>}"
"${RAY_CLI}" job submit \
  --address="${RAY_ADDRESS}" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  --no-wait \
  -- bash "${SCRIPT_PATH}" --run-in-ray-job
