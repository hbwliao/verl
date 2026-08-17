#!/bin/bash
set -x

# ========= 路径配置 =========
MODEL_PATH=/home/work/mahaibo_data/model/gemmax2/v4.1_9b_rag
DATA_DIR=/home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/traindatacode/grpo/grpo1.0
REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_my_en.py
REWARD_NAME=compute_score
WANDB_API_KEY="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"
VERL_ROOT=/home/work/mahaibo_data/git_project/verl/verl

# ========= 资源分配 =========
# 训练：1个节点 x 1 GPU
TRAIN_NNODES=1
TRAIN_GPUS_PER_NODE=1
# 推理：1个节点 x 1 GPU
ROLLOUT_NNODES=1
ROLLOUT_GPUS_PER_NODE=1

ray job submit \
    --address="http://127.0.0.1:8265" \
    --runtime-env-json '{
        "env_vars": {
            "PYTHONPATH": "'"${VERL_ROOT}"'",
            "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "WANDB_API_KEY": "'"${WANDB_API_KEY}"'"
        }
    }' \
    --no-wait \
    -- \
    bash -c "cd ${VERL_ROOT} && python3 -m verl.experimental.one_step_off_policy.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=${DATA_DIR}/train.parquet \
    data.val_files=${DATA_DIR}/test.parquet \
    data.train_batch_size=64 \
    data.max_prompt_length=128 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2048 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=1024 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.bypass_mode=True \
    trainer.critic_warmup=0 \
    trainer.resume_mode=disable \
    trainer.default_local_dir=/home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/9b/Rollout_Server_mode_1 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
    'trainer.logger=[\"console\",\"wandb\"]' \
    trainer.project_name=verl_grpo_example_mt \
    trainer.experiment_name=bpo_ms_en_multi_rollout_server \
    reward.custom_reward_function.path=${REWARD_PATH} \
    reward.custom_reward_function.name=${REWARD_NAME} \
    trainer.nnodes=${TRAIN_NNODES} \
    trainer.n_gpus_per_node=${TRAIN_GPUS_PER_NODE} \
    rollout.nnodes=${ROLLOUT_NNODES} \
    rollout.n_gpus_per_node=${ROLLOUT_GPUS_PER_NODE} \
    trainer.save_freq=20 \
    trainer.test_freq=50 \
    trainer.total_epochs=2"