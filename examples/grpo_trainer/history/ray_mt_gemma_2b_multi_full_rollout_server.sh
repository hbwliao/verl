#!/usr/bin/env bash
set -x

export MODEL_PATH=/home/work/mahaibo_data/model/gemmax2/v4.2_2b_rag
export DATA_DIR=/home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/traindatacode/grpo/grpo3.0
export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_my_en.py
export REWARD_NAME=compute_score
export WANDB_API_KEY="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"

TRAIN_NNODES=4
TRAIN_GPUS_PER_NODE=1
ROLLOUT_NNODES=1
ROLLOUT_GPUS_PER_NODE=1

# actor_rollout_ref.actor.use_dynamic_bsz=True \
# actor_rollout_ref.actor.ppo_max_token_len_per_gpu=20480 \

python3 -m verl.experimental.one_step_off_policy.main_ppo \
    reward.num_workers=1 \
    trainer.val_before_train=False \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=True \
    algorithm.rollout_correction.bypass_mode=True \
    data.train_files=${DATA_DIR}/train.parquet \
    data.val_files=${DATA_DIR}/test.parquet \
    data.train_batch_size=64 \
    data.max_prompt_length=512 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.actor.optim.lr=5e-5 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=1024 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
    trainer.critic_warmup=0 \
    trainer.resume_mode=disable \
    trainer.default_local_dir=/home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.1_rag_kltrue \
    'trainer.logger=["console","wandb"]' \
    actor_rollout_ref.rollout.temperature=0.9 \
    trainer.project_name=verl_grpo_example_mt \
    trainer.experiment_name=bpo_ms_en_multi_rollout_server \
    reward.custom_reward_function.path=${REWARD_PATH} \
    reward.custom_reward_function.name=${REWARD_NAME} \
    trainer.nnodes=${TRAIN_NNODES} \
    trainer.n_gpus_per_node=${TRAIN_GPUS_PER_NODE} \
    rollout.nnodes=${ROLLOUT_NNODES} \
    rollout.n_gpus_per_node=${ROLLOUT_GPUS_PER_NODE} \
    trainer.save_freq=100 \
    trainer.test_freq=50 \
    trainer.max_actor_ckpt_to_keep=3 \
    trainer.total_epochs=5