#!/usr/bin/env bash
# cd /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer;bash start_one_node.sh
# cd /home/work/mahaibo_data/git_project/verl/verl/examples/grpo_trainer
# source /home/work/mahaibo_data/miniconda3/bin/activate;conda activate verl_cu129

source /home/work/mahaibo_data/miniconda3/bin/activate
conda activate verl_cu129

export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_LEVEL=0
export NCCL_DEBUG=INFO
export NCCL_SOCKET_NTHREADS=4
export NCCL_NSOCKS_PERTHREAD=4

ray start --address="10.203.8.69:6379"
log "Starting Ray WORKER, joining 10.203.0.29:6379"

log "打印ip"
ip addr show | grep -E "^[0-9]+:|inet "

log ip addr show eth0

# 保持存活 + 定期打印状态
log "Worker joined cluster. Entering keep-alive loop."
while true; do
ray status 2>/dev/null || log "ray status check failed, will retry ..."
sleep 60
done