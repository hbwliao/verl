#### run_qwen3-8b.sh
# /home/work/llm_model/grant/verl/examples/grpo_trainer/run_qwen3-8b-ais.sh. reference
#	cd /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer;source /home/work/mahaibo_data/miniconda3/bin/activate;conda activate verl_cu129;bash /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/ray_mt_gemma_2b_single_scoremodel_lora.sh
set -x

# export MODEL_PATH=/home/work/mahaibo_data/model/gemmax2/v4.1_9b_rag
# export MODEL_PATH=/home/work/mahaibo_data/model/gemmax2/v4.1_2b_rag
export MODEL_PATH=/home/work/oym_data1/bpo/cs_ms_en/model/sft/gemmax2b_v2.2/v4.2_rag

# export MODEL_PATH=/home/work/mahaibo_data/model/gemmax2/GemmaX2-28-2B-v0.1

export HOME=/home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/traindatacode/grpo/grpo4.0

# export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_my_en_hybrid.py
export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_my_en_commet.py
export REWARD_NAME=compute_score

# The score model should be started separately as an HTTP service before training.
# Expected endpoint: POST ${RM_URL} with src_lang/tgt_lang/src_text/tgt_text, returning {"score": <float>}
# or {"rm_score": <float>} or {"score_3_4": <float>}.
# src_lang/tgt_lang are read from each sample's extra_info['src_lang'] and extra_info['tgt_lang'].


#source /home/work/mahaibo_data/miniconda3/bin/activate; conda activate verl_cu129;cd /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer;

# export RM_URL=${RM_URL:-http://127.0.0.1:8908/score}
export SETUPTOOLS_USE_DISTUTILS="local"
export RM_URL=${RM_URL:-http://10.67.48.90:8908/score}

export RULE_WEIGHT=${RULE_WEIGHT:-0.7}
export RM_WEIGHT=${RM_WEIGHT:-0.3}
export RM_TIMEOUT=${RM_TIMEOUT:-120.0}
export RM_SCORE_SCALE=${RM_SCORE_SCALE:-minus_one_to_one}
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}

export WANDB_API_KEY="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"


python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$HOME/train.parquet \
    data.val_files=$HOME/test.parquet \
    data.train_batch_size=64 \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.lora_rank=16 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.rollout.load_format="safetensors" \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=5e-5 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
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
    trainer.default_local_dir=/home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/no_dynamic_scoremodel_2 \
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
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.total_epochs=2 $@
