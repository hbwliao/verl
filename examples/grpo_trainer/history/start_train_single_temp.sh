# RM_TIMEOUT=120 RM_URL=http://10.203.0.113:8908/score bash /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/ray_mt_gemma_2b_single_scoremodel_lora.sh


# RM_TIMEOUT=120 RM_URL=http://10.203.0.116:8910/score bash /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/ray_mt_gemma_2b_single_scoremodel_lora.sh


#source /home/work/mahaibo_data/miniconda3/bin/activate; 
#conda activate verl_cu129
#cd /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/
#nohup bash start_train_single_temp.sh &


SETUPTOOLS_USE_DISTUTILS=local \
RM_TIMEOUT=120 \
RM_URL=http://10.203.8.39:8910/score \
bash /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer/ray_mt_gemma_2b_single_scoremodel_lora.sh