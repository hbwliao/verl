#!/usr/bin/env bash
set -x

# 4-GPU LoRA GRPO training for br-id.
# Hyperparameters are aligned with single_score_2b_lora_5.1_base_reward_gemini2.5.sh.

# Runtime variables are exported by ray_mt_gemma_ais_4gpu_gemini2.5.sh.
# Keep HOME semantics consistent with the existing single-card script.
export HOME=${GRPO_DATA_DIR}

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$HOME/train.parquet \
    data.val_files=$HOME/test.parquet \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.lora_rank=16 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.rollout.load_format="safetensors" \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=3e-5 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.n=8 \
    +actor_rollout_ref.rollout.sampling_strategy=$ROLLOUT_SAMPLING_STRATEGY \
    +actor_rollout_ref.rollout.beam_search.temperature=$BEAM_SEARCH_TEMPERATURE \
    +actor_rollout_ref.rollout.beam_search.length_penalty=$BEAM_SEARCH_LENGTH_PENALTY \
    +actor_rollout_ref.rollout.beam_search.ignore_eos=$BEAM_SEARCH_IGNORE_EOS \
    +actor_rollout_ref.rollout.beam_search.include_stop_str_in_output=$BEAM_SEARCH_INCLUDE_STOP_STR \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    trainer.default_local_dir=/home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/gemma_2b/base_7.0_grpo_5.1_gemini_comet_4gpu \
    trainer.resume_mode=disable \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo_example_mt' \
    trainer.experiment_name='bpo_ms_en_single_scoremodel' \
    reward.num_workers=$REWARD_NUM_WORKERS \
    reward.custom_reward_function.path=$REWARD_PATH \
    reward.custom_reward_function.name=$REWARD_NAME \
    +reward.custom_reward_function.reward_kwargs.rm_url=$RM_URL \
    +reward.custom_reward_function.reward_kwargs.rule_weight=$RULE_WEIGHT \
    +reward.custom_reward_function.reward_kwargs.rm_weight=$RM_WEIGHT \
    +reward.custom_reward_function.reward_kwargs.rm_timeout=$RM_TIMEOUT \
    +reward.custom_reward_function.reward_kwargs.rm_score_scale=$RM_SCORE_SCALE \
    +reward.custom_reward_function.reward_kwargs.language_detect_url=$LANGUAGE_DETECT_URL \
    +reward.custom_reward_function.reward_kwargs.language_timeout=$LANGUAGE_TIMEOUT \
    +reward.custom_reward_function.reward_kwargs.language_max_retries=$LANGUAGE_MAX_RETRIES \
    +reward.custom_reward_function.reward_kwargs.language_retry_sleep=$LANGUAGE_RETRY_SLEEP \
    +reward.custom_reward_function.reward_kwargs.language_max_concurrency=$LANGUAGE_MAX_CONCURRENCY \
    +reward.custom_reward_function.reward_kwargs.language_batch_size=$LANGUAGE_BATCH_SIZE \
    +reward.custom_reward_function.reward_kwargs.language_batch_wait_ms=$LANGUAGE_BATCH_WAIT_MS \
    +reward.custom_reward_function.reward_kwargs.language_queue_size=$LANGUAGE_QUEUE_SIZE \
    +reward.custom_reward_function.reward_kwargs.short_text_max_src_len=$SHORT_TEXT_MAX_SRC_LEN \
    +reward.custom_reward_function.reward_kwargs.short_text_max_extra_tokens=$SHORT_TEXT_MAX_EXTRA_TOKENS \
    +reward.custom_reward_function.reward_kwargs.short_text_length_penalty=$SHORT_TEXT_LENGTH_PENALTY \
    +reward.custom_reward_function.reward_kwargs.disable_language_reward_for_short_text=$DISABLE_LANGUAGE_REWARD_FOR_SHORT_TEXT \
    +reward.custom_reward_function.reward_kwargs.must_gt_input_path=$MUST_GT_INPUT_PATH \
    +reward.custom_reward_function.reward_kwargs.must_gt_reward_bonus=$MUST_GT_REWARD_BONUS \
    +reward.custom_reward_function.reward_kwargs.llm_model=${LLM_MODEL:-gemini-2.5-flash} \
    +reward.custom_reward_function.reward_kwargs.llm_max_workers=${LLM_MAX_WORKERS:-128} \
    +reward.custom_reward_function.reward_kwargs.llm_validation_max_workers=${LLM_VALIDATION_MAX_WORKERS:-128} \
    +reward.custom_reward_function.reward_kwargs.llm_rate_limit_per_minute=${LLM_RATE_LIMIT_PER_MINUTE:-900} \
    trainer.n_gpus_per_node=${TRAIN_GPUS_PER_NODE} \
    trainer.nnodes=${TRAIN_NNODES} \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.total_epochs=2 "$@"
