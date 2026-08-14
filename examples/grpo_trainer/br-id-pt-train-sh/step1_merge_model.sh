cd /home/work/mahaibo_data/git_project/verl/verl
source /home/work/mahaibo_data/miniconda3/bin/activate; 
conda activate verl_cu129


python -m verl.model_merger merge \
  --backend fsdp \
  --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/lmt_beamsearch/grpo_4.2_comet_lora/global_step_330/actor \
  --target_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/lmt_beamsearch/grpo_4.2_comet_lora/global_step_330/hf_lora

cp /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/lmt_beamsearch/grpo_4.2_comet_lora/global_step_330/actor/lora_adapter/adapter_config.json \
   /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/lmt_beamsearch/grpo_4.2_comet_lora/global_step_330/hf_lora/lora_adapter/adapter_config.json


# /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/gemma_2b/grpo_4.3_comet_lora/global_step_138
# /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/lmt_beamsearch/grpo_4.2_comet_lora/global_step_250
# /home/work/mahaibo_data/git_project/verl/verl/model/bpo/br_id/2b/lmt_beamsearch/grpo_4.2_comet_lora/global_step_50