python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.0_rag/global_step_20/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v4.2_2b_rag_grpo

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.0_rag/global_step_40/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v4.2_2b_rag_grpo_40


python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.0_rag/global_step_40/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v4.2_2b_rag_grpo_60


python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.0_rag/global_step_220/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v4.2_2b_rag_grpo_220


python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.0_rag_kltrue/global_step_220/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v4.2_2b_rag_grpo_220_kltrue

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.0_rag_kltrue/global_step_60/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v4.2_2b_rag_grpo_60_kltrue

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.0_rag_kltrue/global_step_20/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v4.2_2b_rag_grpo_20_kltrue


python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.2_rag_kltrue/global_step_40/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v5.2_2b_rag_grpo_40_kltrue


python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.2_rag_kltrue/global_step_60/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v5.2_2b_rag_grpo_60_kltrue


python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.1_rag_kltrue/global_step_150/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v5.1_2b_rag_grpo_150_kltrue

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_5.1_rag_kltrue/global_step_400/actor \
    --target_dir /home/work/mahaibo_data/model/gemmax2/v5.1_2b_rag_grpo_400_kltrue


python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_commet/global_step_300/actor \
    --target_dir /home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/trainmodel/step_300_commet_full




#重新调整
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_commet_2/global_step_300/actor \
    --target_dir /home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/trainmodel/step_300_commet_full

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /home/work/mahaibo_data/git_project/verl/verl/model/bpo/my_en/2b/Rollout_mode_2b_commet_2/global_step_200/actor \
    --target_dir /home/work/llm_model/haibo.ma/code/jupyter/bpo_my_en_task/trainmodel/step_200_commet_full
