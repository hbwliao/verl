#!/usr/bin/env bash
set -x

# Multi-node rollout-server GRPO training with COMET reward and LoRA.
# The core training hyperparameters are kept close to
# ray_mt_gemma_2b_single_scoremodel_lora.sh, while still using the
# one-step/off-policy rollout-server entrypoint.

export SETUPTOOLS_USE_DISTUTILS=${SETUPTOOLS_USE_DISTUTILS:-local}

export MODEL_PATH=${MODEL_PATH:-/home/work/oym_data1/bpo/cs_ms_en/model/sft/gemmax2b_v2.2/v4.2_rag}
export GRPO_DATA_DIR=${GRPO_DATA_DIR:-/home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/traindatacode/grpo/grpo4.0}
export DATA_DIR=${GRPO_DATA_DIR}
export REWARD_PATH=${REWARD_PATH:-/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_my_en_commet.py}
export REWARD_NAME=${REWARD_NAME:-compute_score}

# COMET service should be started separately before training.
export RM_URL=${RM_URL:-http://10.203.8.39:8910/score}
export RM_TIMEOUT=${RM_TIMEOUT:-300}
export RM_MAX_RETRIES=${RM_MAX_RETRIES:-3}
export RM_RETRY_SLEEP=${RM_RETRY_SLEEP:-2.0}
export RM_RETRY_BACKOFF=${RM_RETRY_BACKOFF:-1.5}
export COMMET_FAIL_CLOSED=${COMMET_FAIL_CLOSED:-False}
export BLEU_WEIGHT=${BLEU_WEIGHT:-0.5}
export COMMET_WEIGHT=${COMMET_WEIGHT:-0.5}
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}

export WANDB_API_KEY=${WANDB_API_KEY:-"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"}

# Keep rollout-server resource split configurable. Defaults follow the
# multi rollout-server script, not the single-card LoRA script.
TRAIN_NNODES=${TRAIN_NNODES:-4}
TRAIN_GPUS_PER_NODE=${TRAIN_GPUS_PER_NODE:-1}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-1}

# Core optimization/generation defaults are aligned with the single LoRA script.
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-512}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1024}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
ROLLOUT_N=${ROLLOUT_N:-4}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.4}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-0.7}
ROLLOUT_BYPASS_MODE=${ROLLOUT_BYPASS_MODE:-True}
if [[ "${ROLLOUT_BYPASS_MODE}" == "True" || "${ROLLOUT_BYPASS_MODE}" == "true" ]]; then
    ROLLOUT_CALCULATE_LOG_PROBS=${ROLLOUT_CALCULATE_LOG_PROBS:-True}
else
    ROLLOUT_CALCULATE_LOG_PROBS=${ROLLOUT_CALCULATE_LOG_PROBS:-False}
fi
TOTAL_EPOCHS=${TOTAL_EPOCHS:-2}
SAVE_FREQ=${SAVE_FREQ:-50}
TEST_FREQ=${TEST_FREQ:-50}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-True}

LORA_RANK=${LORA_RANK:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LR=${LR:-5e-5}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.003}

python3 -m verl.experimental.one_step_off_policy.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.bypass_mode=${ROLLOUT_BYPASS_MODE} \
    data.train_files=${DATA_DIR}/train.parquet \
    data.val_files=${DATA_DIR}/test.parquet \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.lora_rank=${LORA_RANK} \
    actor_rollout_ref.model.lora_alpha=${LORA_ALPHA} \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION} \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE} \
    actor_rollout_ref.rollout.calculate_log_probs=${ROLLOUT_CALCULATE_LOG_PROBS} \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
    trainer.critic_warmup=0 \
    trainer.val_before_train=${VAL_BEFORE_TRAIN} \
    trainer.resume_mode=disable \
    trainer.default_local_dir=/home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_commet_lora \
    'trainer.logger=["console","wandb"]' \
    trainer.project_name=verl_grpo_example_mt \
    trainer.experiment_name=bpo_ms_en_multi_rollout_server_commet_lora \
    reward.num_workers=${REWARD_NUM_WORKERS} \
    reward.custom_reward_function.path=${REWARD_PATH} \
    reward.custom_reward_function.name=${REWARD_NAME} \
    +reward.custom_reward_function.reward_kwargs.rm_url=${RM_URL} \
    +reward.custom_reward_function.reward_kwargs.rm_timeout=${RM_TIMEOUT} \
    +reward.custom_reward_function.reward_kwargs.rm_max_retries=${RM_MAX_RETRIES} \
    +reward.custom_reward_function.reward_kwargs.rm_retry_sleep=${RM_RETRY_SLEEP} \
    +reward.custom_reward_function.reward_kwargs.rm_retry_backoff=${RM_RETRY_BACKOFF} \
    +reward.custom_reward_function.reward_kwargs.bleu_weight=${BLEU_WEIGHT} \
    +reward.custom_reward_function.reward_kwargs.commet_weight=${COMMET_WEIGHT} \
    +reward.custom_reward_function.reward_kwargs.commet_fail_closed=${COMMET_FAIL_CLOSED} \
    trainer.nnodes=${TRAIN_NNODES} \
    trainer.n_gpus_per_node=${TRAIN_GPUS_PER_NODE} \
    rollout.nnodes=${ROLLOUT_NNODES} \
    rollout.n_gpus_per_node=${ROLLOUT_GPUS_PER_NODE} \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.max_actor_ckpt_to_keep=3 \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    "$@"
