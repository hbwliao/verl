cd /home/work/mahaibo_data/git_project/verl/verl
source /home/work/mahaibo_data/miniconda3/bin/activate; 
conda activate verl_cu129

python -m verl.model_merger merge \
  --backend fsdp \
  --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/gemma_2b/base_7.0_grpo_5.1_compass_comet_2.0/global_step_74/actor \
  --target_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/gemma_2b/base_7.0_grpo_5.1_compass_comet_2.0/global_step_74/hf_lora

cp /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/gemma_2b/base_7.0_grpo_5.1_compass_comet_2.0/global_step_74/actor/lora_adapter/adapter_config.json \
   /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/gemma_2b/base_7.0_grpo_5.1_compass_comet_2.0/global_step_74/hf_lora/lora_adapter/adapter_config.json


#en-other
# python -m verl.model_merger merge \
#   --backend fsdp \
#   --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/en_other/2b/lmt_4b/grpo2.1_lmt_new_llm_reward/global_step_272/actor \
#   --target_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/en_other/2b/lmt_4b/grpo2.1_lmt_new_llm_reward/global_step_272/hf_lora

# cp /home/work/mahaibo_data/git_project/verl/verl/model/bpo/en_other/2b/lmt_4b/grpo2.1_lmt_new_llm_reward/global_step_272/actor/lora_adapter/adapter_config.json \
#    /home/work/mahaibo_data/git_project/verl/verl/model/bpo/en_other/2b/lmt_4b/grpo2.1_lmt_new_llm_reward/global_step_272/hf_lora/lora_adapter/adapter_config.json


# /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/gemma_2b/grpo_4.3_comet_lora/global_step_138
# /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/lmt_beamsearch/grpo_4.2_comet_lora/global_step_250
# /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/lmt_beamsearch/grpo_4.2_comet_lora/global_step_50

 
#


