#!/usr/bin/env bash

ray stop --force
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_LEVEL=0
export NCCL_DEBUG=INFO
export NCCL_SOCKET_NTHREADS=4
export NCCL_NSOCKS_PERTHREAD=4
ray start --head --port=6379 --dashboard-host=0.0.0.0 --dashboard-port=8265