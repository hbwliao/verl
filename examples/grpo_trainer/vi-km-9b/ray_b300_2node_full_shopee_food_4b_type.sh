#!/usr/bin/env bash
#
# Two-node / two-GPU VERL full-parameter GRPO training for shopee_food.
# Base model: /home/work/audio_sg16_data1/MT/haibo/GRPO/model/shopee_food/checkpoint-53625
# Data:       /home/work/audio_sg16_data1/MT/haibo/GRPO/train_data/shopee_food/grpo1.0
#
# Reward set: spBLEU + length + XCOMET + translation-domain/type classifier.
# The type classifier uses compass-max by default.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SCRIPT="${SCRIPT_DIR}/ray_b300_2node_full_1200ckpt_grpo11_1epoch.sh"

export MODEL_PATH="${MODEL_PATH:-/home/work/audio_sg16_data1/MT/haibo/GRPO/model/shopee_food/checkpoint-53625}"
export GRPO_DATA_DIR="${GRPO_DATA_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/train_data/shopee_food/grpo1.0}"
export OUTPUT_DIR="${OUTPUT_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/output/shopee_food/verl_full_4b_grpo1.0_bs256_tok16384_type_mustgt_3epoch_save61_safe}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-shopee_food_4b_full_grpo1.0_bs256_tok16384_type_mustgt_3epoch_save61_safe}"

export TRAIN_NNODES="${TRAIN_NNODES:-2}"
export TRAIN_GPUS_PER_NODE="${TRAIN_GPUS_PER_NODE:-1}"

# 4B full-parameter model on B300: start aggressively but below the 9B failure profile.
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-256}"
export PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-4}"
export ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}"
export PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}"
export REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-16384}"

export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.25}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-131072}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-512}"
export ROLLOUT_AGENT_NUM_WORKERS="${ROLLOUT_AGENT_NUM_WORKERS:-8}"

export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-False}"
export ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
export ACTOR_LR="${ACTOR_LR:-1e-6}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
export SAVE_FREQ="${SAVE_FREQ:-61}"
export TEST_FREQ="${TEST_FREQ:--1}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-4}"

# Reward switches: keep exactly the requested reward family.
export BLEU_REWARD_ENABLED="${BLEU_REWARD_ENABLED:-False}"
export SPBLEU_REWARD_ENABLED="${SPBLEU_REWARD_ENABLED:-True}"
export FORCE_SPBLEU="${FORCE_SPBLEU:-True}"
export XCOMET_REWARD_ENABLED="${XCOMET_REWARD_ENABLED:-True}"
export LENGTH_REWARD_ENABLED="${LENGTH_REWARD_ENABLED:-True}"
export LANGUAGE_REWARD_ENABLED="${LANGUAGE_REWARD_ENABLED:-False}"
export LLM_REWARD_ENABLED="${LLM_REWARD_ENABLED:-False}"
export TYPE_REWARD_ENABLED="${TYPE_REWARD_ENABLED:-True}"
export MUST_GT_REWARD_ENABLED="${MUST_GT_REWARD_ENABLED:-True}"
export MUST_GT_INPUT_PATH="${MUST_GT_INPUT_PATH:-/home/work/audio_sg16_data1/MT/haibo/GRPO/train_data/shopee_food/grpo1.0/shopee_food_must_gt_src_text.txt}"
export DVAO_REWARD_ENABLED="${DVAO_REWARD_ENABLED:-True}"

export REWARD_NUM_WORKERS="${REWARD_NUM_WORKERS:-12}"
export XCOMET_URL="${XCOMET_URL:-http://10.67.48.142:8910/score}"
export XCOMET_BATCH_SIZE="${XCOMET_BATCH_SIZE:-1024}"
export XCOMET_BATCH_WAIT_MS="${XCOMET_BATCH_WAIT_MS:-20}"
export XCOMET_BATCH_QUEUE_SIZE="${XCOMET_BATCH_QUEUE_SIZE:-2048}"

export TYPE_MODEL="${TYPE_MODEL:-compass-max}"
export TYPE_LABELS="${TYPE_LABELS:-餐饮,其他}"
export TYPE_REWARD_BONUS="${TYPE_REWARD_BONUS:-3.0}"
export TYPE_WEIGHT="${TYPE_WEIGHT:-0.25}"
export TYPE_MAX_WORKERS="${TYPE_MAX_WORKERS:-32}"
export TYPE_RATE_LIMIT_PER_MINUTE="${TYPE_RATE_LIMIT_PER_MINUTE:-900}"
export TYPE_MAX_TOKENS="${TYPE_MAX_TOKENS:-512}"

exec bash "${BASE_SCRIPT}"
