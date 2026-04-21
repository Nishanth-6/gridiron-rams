#!/bin/bash

set -x
# =====================================================
# Conda configuration (force Eagle directories)
# =====================================================
export CONDA_ENVS_PATH=/eagle/UIC-HPC/nbrem/envs
export CONDA_PKGS_DIRS=/eagle/UIC-HPC/nbrem/conda_pkgs

module use /soft/modulefiles
module load conda
module load cudatoolkit-standalone

# Activate conda
conda activate /eagle/UIC-HPC/nbrem/envs/nightly-vllm-env

# =====================================================
# HuggingFace cache (Eagle storage)
# =====================================================
export HF_HOME=/eagle/UIC-HPC/nbrem/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1

# =====================================================
# NCCL / CUDA (Polaris optimized)
# =====================================================
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2
export CUDA_DEVICE_MAX_CONNECTIONS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3

# If NCCL ever hangs, uncomment:
# export NCCL_P2P_DISABLE=1
# export NCCL_IB_DISABLE=1

# =====================================================
# System limits
# =====================================================
ulimit -n 1048576 || true

# =====================================================
# Start vLLM server (TP=4)
# =====================================================
vllm serve zai-org/GLM-4.7-Flash \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 10000 \
    --max-num-seqs 64 \
    --port 8000 \
    --host 0.0.0.0

