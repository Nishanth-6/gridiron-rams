#!/bin/bash
set -xeuo pipefail

module use /soft/modulefiles
module load conda

conda activate /eagle/UIC-HPC/nbrem/envs/nightly-vllm-env

# Fix CXXABI issue
export LD_LIBRARY_PATH=/eagle/UIC-HPC/nbrem/envs/nightly-vllm-env/lib:$LD_LIBRARY_PATH

export HF_HOME=/eagle/UIC-HPC/nbrem/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1

export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2

########################################
# Server 1 — GPUs 0-3
########################################
CUDA_VISIBLE_DEVICES=0,1,2,3 \
vllm serve zai-org/GLM-4.7-Flash \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --max-model-len 2048 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.85 \
  --port 8000 \
  --host 0.0.0.0 \
  --enable-chunked-prefill \
  > vllm_server_8000.log 2>&1 &

PID1=$!
echo "Server 8000 PID: $PID1"

########################################
# Server 2 — GPUs 4-7
########################################
CUDA_VISIBLE_DEVICES=4,5,6,7 \
vllm serve zai-org/GLM-4.7-Flash \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --max-model-len 2048 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.85 \
  --port 8001 \
  --host 0.0.0.0 \
  --enable-chunked-prefill \
  > vllm_server_8001.log 2>&1 &

PID2=$!
echo "Server 8001 PID: $PID2"

wait