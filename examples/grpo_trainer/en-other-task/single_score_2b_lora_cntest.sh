#### run_qwen3-8b.sh
# /home/work/llm_model/grant/verl/examples/grpo_trainer/run_qwen3-8b-ais.sh. reference
#cd /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/br-id-pt-train-sh;source /home/work/mahaibo_data/miniconda3/bin/activate;conda activate verl_cu129;
# nohup bash single_score_2b_lora_cntest.sh &
# ROLLOUT_SAMPLING_STRATEGY=beam_search bash /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/br-id-pt-train-sh/single_score_2b_lora.sh
set -x
# /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/en-other-task/single_score_2b_lora_cntest.sh

export MODEL_PATH=/home/work/oym_data1/Multilingual/model/SFT/LMT-60-4B/data4.0/checkpoint-79662

export HOME=/home/work/llm_model/haibo.ma/code/jupyter/en-to-other/traindatacode/grpo_make/grpo_2.1

# export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_br_id_commet.py
# export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_br_id_commet3.0.py
# export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_br_id_Xcommet_reference_3.0.py
# export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_br_id_commet3.0_dvao.py #
export REWARD_PATH=/home/work/mahaibo_data/git_project/verl/verl/verl/utils/reward_score/mt_bpo_br_id_commet3.0_dvao_nolength.py
export REWARD_NAME=compute_score

# The score model should be started separately as an HTTP service before training.
# Expected endpoint: POST ${RM_URL} with src_lang/tgt_lang/src_text/tgt_text, returning {"score": <float>}
# or {"rm_score": <float>} or {"score_3_4": <float>}.
# src_lang/tgt_lang are read from each sample's extra_info['src_lang'] and extra_info['tgt_lang'].

export SETUPTOOLS_USE_DISTUTILS="local"
#comet
export RM_URL=${RM_URL:-http://10.67.48.196:8910/score}
#xcomet
# export RM_URL=${RM_URL:-http://10.67.48.203:8910/score}

export RULE_WEIGHT=${RULE_WEIGHT:-0.7}
export RM_WEIGHT=${RM_WEIGHT:-0.3}
export RM_TIMEOUT=${RM_TIMEOUT:-120.0}
export RM_SCORE_SCALE=${RM_SCORE_SCALE:-minus_one_to_one}
export LANGUAGE_DETECT_URL=${LANGUAGE_DETECT_URL:-http://api.mt.shopee.io/language/translate/v3/detection/detect}
export LANGUAGE_TIMEOUT=${LANGUAGE_TIMEOUT:-8.0}
export LANGUAGE_MAX_RETRIES=${LANGUAGE_MAX_RETRIES:-1}
export LANGUAGE_RETRY_SLEEP=${LANGUAGE_RETRY_SLEEP:-0.8}
export LANGUAGE_MAX_CONCURRENCY=${LANGUAGE_MAX_CONCURRENCY:-8}
export LANGUAGE_BATCH_SIZE=${LANGUAGE_BATCH_SIZE:-64}
export LANGUAGE_BATCH_WAIT_MS=${LANGUAGE_BATCH_WAIT_MS:-30.0}
export LANGUAGE_QUEUE_SIZE=${LANGUAGE_QUEUE_SIZE:-8192}
export SHORT_TEXT_MAX_SRC_LEN=${SHORT_TEXT_MAX_SRC_LEN:-2}
export SHORT_TEXT_MAX_EXTRA_TOKENS=${SHORT_TEXT_MAX_EXTRA_TOKENS:-1}
export SHORT_TEXT_LENGTH_PENALTY=${SHORT_TEXT_LENGTH_PENALTY:--3.0}
export DISABLE_LANGUAGE_REWARD_FOR_SHORT_TEXT=${DISABLE_LANGUAGE_REWARD_FOR_SHORT_TEXT:-True}
export MUST_GT_INPUT_PATH=${MUST_GT_INPUT_PATH:-/home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/en-other-task/en_other_must_gt.txt}
export MUST_GT_REWARD_BONUS=${MUST_GT_REWARD_BONUS:-3.0}
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}
export REWARD_VERBOSE_LOG=${REWARD_VERBOSE_LOG:-0}
export REWARD_STEP_SUMMARY=${REWARD_STEP_SUMMARY:-1}
export ROLLOUT_SAMPLING_STRATEGY=${ROLLOUT_SAMPLING_STRATEGY:-native}
export BEAM_SEARCH_TEMPERATURE=${BEAM_SEARCH_TEMPERATURE:-0.0}
export BEAM_SEARCH_LENGTH_PENALTY=${BEAM_SEARCH_LENGTH_PENALTY:-1.0}
export BEAM_SEARCH_IGNORE_EOS=${BEAM_SEARCH_IGNORE_EOS:-False}
export BEAM_SEARCH_INCLUDE_STOP_STR=${BEAM_SEARCH_INCLUDE_STOP_STR:-False}
export LLM_MAX_WORKERS=${LLM_MAX_WORKERS:-64}
export LLM_VALIDATION_MAX_WORKERS=${LLM_VALIDATION_MAX_WORKERS:-64}
export LLM_VALIDATION_SAMPLE_RATIO=${LLM_VALIDATION_SAMPLE_RATIO:-0.3}
export LLM_VALIDATION_MAX_SAMPLES=${LLM_VALIDATION_MAX_SAMPLES:-3000}

export WANDB_API_KEY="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"

#train_batch_size=128  ppo_mini_batch_size=32

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$HOME/train.parquet \
    data.val_files=$HOME/test.parquet \
    data.train_batch_size=128 \
    data.max_prompt_length=256 \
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
    actor_rollout_ref.rollout.n=8 \
    +actor_rollout_ref.rollout.sampling_strategy=$ROLLOUT_SAMPLING_STRATEGY \
    +actor_rollout_ref.rollout.beam_search.temperature=$BEAM_SEARCH_TEMPERATURE \
    +actor_rollout_ref.rollout.beam_search.length_penalty=$BEAM_SEARCH_LENGTH_PENALTY \
    +actor_rollout_ref.rollout.beam_search.ignore_eos=$BEAM_SEARCH_IGNORE_EOS \
    +actor_rollout_ref.rollout.beam_search.include_stop_str_in_output=$BEAM_SEARCH_INCLUDE_STOP_STR \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    trainer.default_local_dir=/home/work/mahaibo_data/git_project/verl/verl/model/bpo/en_other/2b/lmt_4b/grpo2.1_cn_llm_reward_no_length \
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
    +reward.custom_reward_function.reward_kwargs.llm_max_workers=$LLM_MAX_WORKERS \
    +reward.custom_reward_function.reward_kwargs.llm_validation_max_workers=$LLM_VALIDATION_MAX_WORKERS \
    +reward.custom_reward_function.reward_kwargs.llm_validation_sample_ratio=$LLM_VALIDATION_SAMPLE_RATIO \
    +reward.custom_reward_function.reward_kwargs.llm_validation_max_samples=$LLM_VALIDATION_MAX_SAMPLES \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.total_epochs=2 $@
