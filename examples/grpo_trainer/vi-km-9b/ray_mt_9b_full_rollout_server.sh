#!/usr/bin/env bash
set -euxo pipefail

# vi-km 9B full-parameter GRPO with separated rollout server.
# Resource layout for this two-node, one-GPU-per-node cluster:
#   actor + reference pool: 1 node x 1 GPU
#   vLLM rollout pool:      1 node x 1 GPU
#
# This script expects an existing Ray cluster. Use
# ray_mt_gemma_ais_6gpu_full_rollout_server.sh on AIS to start the cluster.

SCRIPT_DIR="/home/work/audio_sg16_data1/MT/haibo/GRPO/verl/verl/examples/grpo_trainer/vi-km-9b"
VERL_ROOT="/home/work/audio_sg16_data1/MT/haibo/GRPO/verl/verl"
VERL_PYTHON="${VERL_PYTHON:-/home/work/audio_sg16_data1/MT/conda/envs/verl_cu129/bin/python}"

export MODEL_PATH=${MODEL_PATH:-/home/work/audio_sg16_data1/MT/haibo/GRPO/model/vi-km-9b-1.0}
export GRPO_DATA_DIR=${GRPO_DATA_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/train_data/grpo1.0}
export REWARD_PATH=${REWARD_PATH:-${VERL_ROOT}/verl/utils/reward_score/mt_bpo_br_id_commet3.0_dvao.py}
export REWARD_NAME=${REWARD_NAME:-compute_score}
export OUTPUT_DIR=${OUTPUT_DIR:-/home/work/audio_sg16_data1/MT/haibo/GRPO/output/vi-km-9b-1.0/grpo1.0/b300_2node_rollout_server}

export SETUPTOOLS_USE_DISTUTILS=${SETUPTOOLS_USE_DISTUTILS:-local}
unset WANDB_API_KEY

# Reward switches are controlled first by mt_bpo_br_id_commet3.0_dvao.py.
# These legacy env vars are kept aligned with that file's current defaults.
export BLEU_REWARD=${BLEU_REWARD:-1}
export SPBLEU_REWARD=${SPBLEU_REWARD:-1}
export COMMET_REWARD=${COMMET_REWARD:-0}
export XCOMET_REWARD=${XCOMET_REWARD:-1}
export LENGTH_REWARD=${LENGTH_REWARD:-1}
export LANGE_DETECT_REWARD=${LANGE_DETECT_REWARD:-0}
export LANGUAGE_REWARD_ENABLED=${LANGUAGE_REWARD_ENABLED:-False}
export LLM_REWARD=${LLM_REWARD:-0}
export MUST_GT_REWARD=${MUST_GT_REWARD:-1}
export DVAO_REWARD=${DVAO_REWARD:-1}
export DVAO_MAX_WEIGHT_XCOMET=${DVAO_MAX_WEIGHT_XCOMET:-0.50}
export DVAO_MIN_WEIGHT_XCOMET=${DVAO_MIN_WEIGHT_XCOMET:-0.25}
export DVAO_MAX_WEIGHT_LENGTH=${DVAO_MAX_WEIGHT_LENGTH:-0.25}
export DVAO_MIN_WEIGHT_LENGTH=${DVAO_MIN_WEIGHT_LENGTH:-0.15}

# COMET / language reward service configuration.
export RM_URL=${RM_URL:-http://10.67.48.196:8910/score}
export RULE_WEIGHT=${RULE_WEIGHT:-0.7}
export RM_WEIGHT=${RM_WEIGHT:-0.3}
export RM_TIMEOUT=${RM_TIMEOUT:-120.0}
export RM_SCORE_SCALE=${RM_SCORE_SCALE:-minus_one_to_one}
export XCOMET_URL=${XCOMET_URL:-http://10.67.48.195:8910/score}
export XCOMET_WEIGHT=${XCOMET_WEIGHT:-0.25}
export XCOMET_TIMEOUT=${XCOMET_TIMEOUT:-${RM_TIMEOUT}}
export XCOMET_SCORE_TRANSFORM=${XCOMET_SCORE_TRANSFORM:-raw}
export XCOMET_NORM_GAMMA=${XCOMET_NORM_GAMMA:-2.0}
export LENGTH_NORM_GAMMA=${LENGTH_NORM_GAMMA:-2.0}
export LENGTH_REPETITION_PENALTY=${LENGTH_REPETITION_PENALTY:-1}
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
export MUST_GT_INPUT_PATH=${MUST_GT_INPUT_PATH:-${SCRIPT_DIR}/vi_km_must_gt.txt}
export MUST_GT_REWARD_BONUS=${MUST_GT_REWARD_BONUS:-3.0}
export GT_INJECTION_FORCE_MUST_GT_INPUT=${GT_INJECTION_FORCE_MUST_GT_INPUT:-1}

export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}
export REWARD_VERBOSE_LOG=${REWARD_VERBOSE_LOG:-0}
export REWARD_STEP_SUMMARY=${REWARD_STEP_SUMMARY:-1}

export LLM_MAX_WORKERS=${LLM_MAX_WORKERS:-64}
export LLM_VALIDATION_MAX_WORKERS=${LLM_VALIDATION_MAX_WORKERS:-64}
export LLM_VALIDATION_SAMPLE_RATIO=${LLM_VALIDATION_SAMPLE_RATIO:-0.3}
export LLM_VALIDATION_MAX_SAMPLES=${LLM_VALIDATION_MAX_SAMPLES:-3000}

export ROLLOUT_SAMPLING_STRATEGY=${ROLLOUT_SAMPLING_STRATEGY:-native}
export BEAM_SEARCH_TEMPERATURE=${BEAM_SEARCH_TEMPERATURE:-0.0}
export BEAM_SEARCH_LENGTH_PENALTY=${BEAM_SEARCH_LENGTH_PENALTY:-1.0}
export BEAM_SEARCH_IGNORE_EOS=${BEAM_SEARCH_IGNORE_EOS:-False}
export BEAM_SEARCH_INCLUDE_STOP_STR=${BEAM_SEARCH_INCLUDE_STOP_STR:-False}

# Role resources.
export TRAIN_NNODES=${TRAIN_NNODES:-1}
export TRAIN_GPUS_PER_NODE=${TRAIN_GPUS_PER_NODE:-1}
export REF_NNODES=${REF_NNODES:-0}
export REF_GPUS_PER_NODE=${REF_GPUS_PER_NODE:-0}
export REF_NUM_REPLICAS=${REF_NUM_REPLICAS:-1}
export REF_REPLICA_SIZE=${REF_REPLICA_SIZE:-1}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
export ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-1}
export ROLE_SAME_HOST_AFFINITY=${ROLE_SAME_HOST_AFFINITY:-0}
export ROLE_SAME_HOST_AFFINITY_STRICT=${ROLE_SAME_HOST_AFFINITY_STRICT:-0}
export ROLE_AFFINITY_RESOURCE_PREFIX=${ROLE_AFFINITY_RESOURCE_PREFIX:-physical_host_}
export ROLE_ROLLOUT_FOLLOW_TRAINER_POOL=${ROLE_ROLLOUT_FOLLOW_TRAINER_POOL:-0}
export ROLE_ROLLOUT_AFFINITY_STRICT=${ROLE_ROLLOUT_AFFINITY_STRICT:-0}

# Conservative 9B full-parameter defaults. Increase after the first stable run.
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-128}
export PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
export ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU=${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-2048}
export ROLLOUT_N=${ROLLOUT_N:-4}
export ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE=${ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE:-1}
export ROLLOUT_DATA_PARALLEL_SIZE=${ROLLOUT_DATA_PARALLEL_SIZE:-1}
export ROLLOUT_PIPELINE_MODEL_PARALLEL_SIZE=${ROLLOUT_PIPELINE_MODEL_PARALLEL_SIZE:-1}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.45}
export ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}
export REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}
export REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-1024}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-512}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-512}
export ACTOR_LR=${ACTOR_LR:-1e-5}
export ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-True}
export ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-True}
export REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-False}
export SAVE_FREQ=${SAVE_FREQ:-400}
export TEST_FREQ=${TEST_FREQ:-400}
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-2}

for required_path in \
  "${MODEL_PATH}" \
  "${GRPO_DATA_DIR}/train.parquet" \
  "${GRPO_DATA_DIR}/test.parquet" \
  "${REWARD_PATH}" \
  "${MUST_GT_INPUT_PATH}"; do
  if [ ! -e "${required_path}" ]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 1
  fi
done

if [ "${ACTOR_PARAM_OFFLOAD}" != "True" ] && [ "${ACTOR_PARAM_OFFLOAD}" != "true" ] && [ "${ACTOR_PARAM_OFFLOAD}" != "1" ]; then
  if [ "${ACTOR_OPTIMIZER_OFFLOAD}" = "True" ] || [ "${ACTOR_OPTIMIZER_OFFLOAD}" = "true" ] || [ "${ACTOR_OPTIMIZER_OFFLOAD}" = "1" ]; then
    echo "Invalid FSDP offload config: ACTOR_OPTIMIZER_OFFLOAD=True requires ACTOR_PARAM_OFFLOAD=True in this engine." >&2
    echo "Use both True for safer 9B full training, or set both False if GPU memory is sufficient." >&2
    exit 1
  fi
fi

cd "${VERL_ROOT}"

"${VERL_PYTHON}" -m verl.experimental.one_step_off_policy.main_ppo \
    reward.num_workers="${REWARD_NUM_WORKERS}" \
    trainer.val_before_train=False \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.bypass_mode=True \
    data.train_files="${GRPO_DATA_DIR}/train.parquet" \
    data.val_files="${GRPO_DATA_DIR}/test.parquet" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.param_offload="${ACTOR_PARAM_OFFLOAD}" \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="${ACTOR_OPTIMIZER_OFFLOAD}" \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.ref.fsdp_config.param_offload="${REF_PARAM_OFFLOAD}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE}" \
    actor_rollout_ref.rollout.data_parallel_size="${ROLLOUT_DATA_PARALLEL_SIZE}" \
    actor_rollout_ref.rollout.pipeline_model_parallel_size="${ROLLOUT_PIPELINE_MODEL_PARALLEL_SIZE}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
    +actor_rollout_ref.rollout.sampling_strategy="${ROLLOUT_SAMPLING_STRATEGY}" \
    +actor_rollout_ref.rollout.beam_search.temperature="${BEAM_SEARCH_TEMPERATURE}" \
    +actor_rollout_ref.rollout.beam_search.length_penalty="${BEAM_SEARCH_LENGTH_PENALTY}" \
    +actor_rollout_ref.rollout.beam_search.ignore_eos="${BEAM_SEARCH_IGNORE_EOS}" \
    +actor_rollout_ref.rollout.beam_search.include_stop_str_in_output="${BEAM_SEARCH_INCLUDE_STOP_STR}" \
    trainer.critic_warmup=0 \
    trainer.resume_mode=disable \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    'trainer.logger=["console"]' \
    trainer.project_name=verl_grpo_example_vi_km \
    trainer.experiment_name=vi_km_9b_full_rollout_server \
    reward.custom_reward_function.path="${REWARD_PATH}" \
    reward.custom_reward_function.name="${REWARD_NAME}" \
    +reward.custom_reward_function.reward_kwargs.rm_url="${RM_URL}" \
    +reward.custom_reward_function.reward_kwargs.rule_weight="${RULE_WEIGHT}" \
    +reward.custom_reward_function.reward_kwargs.rm_weight="${RM_WEIGHT}" \
    +reward.custom_reward_function.reward_kwargs.rm_timeout="${RM_TIMEOUT}" \
    +reward.custom_reward_function.reward_kwargs.rm_score_scale="${RM_SCORE_SCALE}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_url="${XCOMET_URL}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_weight="${XCOMET_WEIGHT}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_timeout="${XCOMET_TIMEOUT}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_score_transform="${XCOMET_SCORE_TRANSFORM}" \
    +reward.custom_reward_function.reward_kwargs.xcomet_norm_gamma="${XCOMET_NORM_GAMMA}" \
    +reward.custom_reward_function.reward_kwargs.length_norm_gamma="${LENGTH_NORM_GAMMA}" \
    +reward.custom_reward_function.reward_kwargs.length_repetition_penalty="${LENGTH_REPETITION_PENALTY}" \
    +reward.custom_reward_function.reward_kwargs.language_detect_url="${LANGUAGE_DETECT_URL}" \
    +reward.custom_reward_function.reward_kwargs.language_reward_enabled="${LANGUAGE_REWARD_ENABLED}" \
    +reward.custom_reward_function.reward_kwargs.language_timeout="${LANGUAGE_TIMEOUT}" \
    +reward.custom_reward_function.reward_kwargs.language_max_retries="${LANGUAGE_MAX_RETRIES}" \
    +reward.custom_reward_function.reward_kwargs.language_retry_sleep="${LANGUAGE_RETRY_SLEEP}" \
    +reward.custom_reward_function.reward_kwargs.language_max_concurrency="${LANGUAGE_MAX_CONCURRENCY}" \
    +reward.custom_reward_function.reward_kwargs.language_batch_size="${LANGUAGE_BATCH_SIZE}" \
    +reward.custom_reward_function.reward_kwargs.language_batch_wait_ms="${LANGUAGE_BATCH_WAIT_MS}" \
    +reward.custom_reward_function.reward_kwargs.language_queue_size="${LANGUAGE_QUEUE_SIZE}" \
    +reward.custom_reward_function.reward_kwargs.short_text_max_src_len="${SHORT_TEXT_MAX_SRC_LEN}" \
    +reward.custom_reward_function.reward_kwargs.short_text_max_extra_tokens="${SHORT_TEXT_MAX_EXTRA_TOKENS}" \
    +reward.custom_reward_function.reward_kwargs.short_text_length_penalty="${SHORT_TEXT_LENGTH_PENALTY}" \
    +reward.custom_reward_function.reward_kwargs.disable_language_reward_for_short_text="${DISABLE_LANGUAGE_REWARD_FOR_SHORT_TEXT}" \
    +reward.custom_reward_function.reward_kwargs.must_gt_input_path="${MUST_GT_INPUT_PATH}" \
    +reward.custom_reward_function.reward_kwargs.must_gt_reward_bonus="${MUST_GT_REWARD_BONUS}" \
    +reward.custom_reward_function.reward_kwargs.llm_max_workers="${LLM_MAX_WORKERS}" \
    +reward.custom_reward_function.reward_kwargs.llm_validation_max_workers="${LLM_VALIDATION_MAX_WORKERS}" \
    +reward.custom_reward_function.reward_kwargs.llm_validation_sample_ratio="${LLM_VALIDATION_SAMPLE_RATIO}" \
    +reward.custom_reward_function.reward_kwargs.llm_validation_max_samples="${LLM_VALIDATION_MAX_SAMPLES}" \
    +gt_injection.force_must_gt_input="${GT_INJECTION_FORCE_MUST_GT_INPUT}" \
    trainer.nnodes="${TRAIN_NNODES}" \
    trainer.n_gpus_per_node="${TRAIN_GPUS_PER_NODE}" \
    +ref.nnodes="${REF_NNODES}" \
    +ref.n_gpus_per_node="${REF_GPUS_PER_NODE}" \
    +ref.num_replicas="${REF_NUM_REPLICAS}" \
    +ref.replica_size="${REF_REPLICA_SIZE}" \
    rollout.nnodes="${ROLLOUT_NNODES}" \
    rollout.n_gpus_per_node="${ROLLOUT_GPUS_PER_NODE}" \
    +resource_pool_affinity.enabled="${ROLE_SAME_HOST_AFFINITY}" \
    +resource_pool_affinity.strict="${ROLE_SAME_HOST_AFFINITY_STRICT}" \
    +resource_pool_affinity.resource_prefix="${ROLE_AFFINITY_RESOURCE_PREFIX}" \
    +resource_pool_affinity.trainer_pool=True \
    +resource_pool_affinity.ref_pool=True \
    +resource_pool_affinity.rollout_follow_trainer_pool="${ROLE_ROLLOUT_FOLLOW_TRAINER_POOL}" \
    +resource_pool_affinity.rollout_strict="${ROLE_ROLLOUT_AFFINITY_STRICT}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.max_actor_ckpt_to_keep=3 \
    trainer.total_epochs="${TOTAL_EPOCHS}" "$@"
