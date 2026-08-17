#### run_qwen3-8b.sh
# /home/work/llm_model/grant/verl/examples/grpo_trainer/run_qwen3-8b-ais.sh. 参考
set -x

export MODEL_PATH=/home/work/mahaibo_data/model/gemmax2/v4.1_9b_rag
export HOME=/home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/traindatacode/grpo/grpo1.0

export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_my_en.py
export REWARD_NAME=compute_score
export WANDB_API_KEY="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"




python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$HOME/train.parquet \
    data.val_files=$HOME/test.parquet \
    data.train_batch_size=512 \
    data.max_prompt_length=128 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.lora_rank=16 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.rollout.load_format="safetensors" \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    trainer.default_local_dir=/home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/9b/Colocation_mode_1 \
    +actor_rollout_ref.model.lora.merge=True \
    trainer.use_legacy_worker_impl=disable \
    trainer.resume_mode=disable \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo_example_mt' \
    trainer.experiment_name='bpo_ms_en_multi' \
    custom_reward_function.path=$REWARD_PATH \
    custom_reward_function.name=$REWARD_NAME \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=4 \
    trainer.save_freq=20 \
    trainer.test_freq=50 \
    trainer.total_epochs=2 $@


# python3 -m verl.trainer.main_ppo \
#     algorithm.adv_estimator=grpo \
#     data.train_files=$HOME/train.parquet \
#     data.val_files=$HOME/test.parquet \
#     data.train_batch_size=16 \
#     data.max_prompt_length=128 \
#     data.max_response_length=256 \
#     data.filter_overlong_prompts=True \
#     data.truncation='error' \
#     actor_rollout_ref.model.lora_rank=16 \
#     actor_rollout_ref.model.lora_alpha=32 \
#     actor_rollout_ref.rollout.load_format="safetensors" \
#     actor_rollout_ref.model.path=$MODEL_PATH \
#     actor_rollout_ref.actor.optim.lr=1e-6 \
#     actor_rollout_ref.model.use_remove_padding=True \
#     actor_rollout_ref.actor.ppo_mini_batch_size=16 \
#     actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
#     actor_rollout_ref.actor.use_kl_loss=True \
#     actor_rollout_ref.actor.kl_loss_coef=0.001 \
#     actor_rollout_ref.actor.kl_loss_type=low_var_kl \
#     actor_rollout_ref.actor.entropy_coeff=0 \
#     actor_rollout_ref.actor.strategy=fsdp2 \
#     actor_rollout_ref.model.enable_gradient_checkpointing=True \
#     actor_rollout_ref.actor.fsdp_config.param_offload=False \
#     actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
#     actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
#     actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
#     actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
#     actor_rollout_ref.rollout.name=vllm \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
#     actor_rollout_ref.rollout.n=4 \
#     actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
#     actor_rollout_ref.ref.fsdp_config.param_offload=False \
#     actor_rollout_ref.rollout.free_cache_engine=True \
#     trainer.default_local_dir=/home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/9b/Colocation_mode_1 \
#     +actor_rollout_ref.model.lora.merge=True \
#     trainer.use_legacy_worker_impl=disable \
#     trainer.resume_mode=disable \
#     algorithm.use_kl_in_reward=False \
#     trainer.critic_warmup=0 \
#     trainer.logger='["console","wandb"]' \
#     trainer.project_name='verl_grpo_example_mt' \
#     trainer.experiment_name='bpo_ms_en_multi' \
#     custom_reward_function.path=$REWARD_PATH \
#     custom_reward_function.name=$REWARD_NAME \
#     trainer.n_gpus_per_node=1 \
#     trainer.nnodes=4 \
#     trainer.save_freq=50 \
#     trainer.test_freq=50 \
#     trainer.total_epochs=2 $@




