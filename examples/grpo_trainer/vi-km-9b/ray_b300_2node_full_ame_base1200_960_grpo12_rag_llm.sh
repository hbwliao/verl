#!/usr/bin/env bash
#
# AME vi->km GRPO full-parameter run with RAG-aware compass-max rewards.
# Runs on Ray head and delegates to the generic two-node full-param script.

set -euo pipefail

BASE_SCRIPT="${BASE_SCRIPT:-/home/work/audio_sg16_data1/MT/haibo/GRPO/verl/verl/examples/grpo_trainer/vi-km-9b/ray_b300_2node_full_1200ckpt_grpo11_1epoch.sh}"

export RAY_ADDRESS="${RAY_ADDRESS:-http://10.117.128.119:8265}"
export MODEL_PATH="${MODEL_PATH:-/home/work/audio_sg16_data1/MT/haibo/GRPO/model/AME/base_1200_960}"
export GRPO_DATA_DIR="${GRPO_DATA_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/train_data/AME/grpo1.2_verl_rag_llm}"
export OUTPUT_DIR="${OUTPUT_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/output/AME/base_1200_960/grpo1.2/verl_full_b300_2node_bs64_n4_mb128_micro4_tok14336_rag_llm_no_pairwise_latestdata_1epoch_stable}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ame_base1200_960_grpo12_rag_llm_bs64_n4_mb128_micro4_tok14336_no_pairwise_latestdata_1epoch_stable}"
export ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-${OUTPUT_DIR}/rollout_samples}"

export TRAIN_NNODES="${TRAIN_NNODES:-2}"
export TRAIN_GPUS_PER_NODE="${TRAIN_GPUS_PER_NODE:-1}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-128}"
export PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-4}"
export ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}"
export PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-14336}"
export REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-14336}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.30}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-262144}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-1024}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-False}"
export ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
export ACTOR_LR="${ACTOR_LR:-1e-6}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export SAVE_FREQ="${SAVE_FREQ:-20}"
export MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-3}"
export TEST_FREQ="${TEST_FREQ:--1}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-4}"

# Explicitly disable old rewards for this experiment.
export BLEU_REWARD_ENABLED="${BLEU_REWARD_ENABLED:-False}"
export SPBLEU_REWARD_ENABLED="${SPBLEU_REWARD_ENABLED:-False}"
export FORCE_SPBLEU="${FORCE_SPBLEU:-False}"
export XCOMET_REWARD_ENABLED="${XCOMET_REWARD_ENABLED:-False}"
export LENGTH_REWARD_ENABLED="${LENGTH_REWARD_ENABLED:-False}"
export LANGUAGE_REWARD_ENABLED="${LANGUAGE_REWARD_ENABLED:-False}"
export LLM_REWARD_ENABLED="${LLM_REWARD_ENABLED:-False}"
export TYPE_REWARD_ENABLED="${TYPE_REWARD_ENABLED:-False}"
export MUST_GT_REWARD_ENABLED="${MUST_GT_REWARD_ENABLED:-False}"
export DVAO_REWARD_ENABLED="${DVAO_REWARD_ENABLED:-True}"
export GT_INJECTION_FORCE_MUST_GT_INPUT="${GT_INJECTION_FORCE_MUST_GT_INPUT:-False}"
export GT_INJECTION_DUPLICATE_RESPONSE="${GT_INJECTION_DUPLICATE_RESPONSE:-False}"

# New RAG-LLM reward. Each dimension is a separate compass-max call; dimensions
# are called concurrently inside a group.
export RAG_LLM_REWARD_ENABLED="${RAG_LLM_REWARD_ENABLED:-True}"
export RAG_LLM_WEIGHT="${RAG_LLM_WEIGHT:-1.0}"
export RAG_LLM_MODEL="${RAG_LLM_MODEL:-compass-max}"
export RAG_LLM_MAX_WORKERS="${RAG_LLM_MAX_WORKERS:-64}"
export RAG_LLM_DIMENSION_MAX_WORKERS="${RAG_LLM_DIMENSION_MAX_WORKERS:-6}"
export RAG_LLM_RATE_LIMIT_PER_MINUTE="${RAG_LLM_RATE_LIMIT_PER_MINUTE:-3600}"
export RAG_LLM_TIMEOUT="${RAG_LLM_TIMEOUT:-60}"
export RAG_LLM_MAX_RETRIES="${RAG_LLM_MAX_RETRIES:-1}"
export RAG_LLM_MAX_TOKENS="${RAG_LLM_MAX_TOKENS:-2048}"
export RAG_LLM_MAX_EXAMPLES="${RAG_LLM_MAX_EXAMPLES:-6}"
export RAG_LLM_DIMENSIONS="${RAG_LLM_DIMENSIONS:-example_pattern_adherence,terminology_consistency,no_over_copying,sentence_function_preservation,example_grounded_adequacy}"
export RAG_LLM_DIMENSION_WEIGHTS="${RAG_LLM_DIMENSION_WEIGHTS:-example_pattern_adherence:1,terminology_consistency:1,no_over_copying:1,sentence_function_preservation:1,example_grounded_adequacy:1}"

exec bash "${BASE_SCRIPT}" "$@"
