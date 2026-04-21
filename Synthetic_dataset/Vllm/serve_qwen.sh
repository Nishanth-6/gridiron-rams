#!/bin/bash

# ==============================
# NCCL / CUDA settings
# ==============================
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2
export CUDA_DEVICE_MAX_CONNECTIONS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3

# ==============================
# HuggingFace cache
# ==============================
export HF_HOME=/eagle/UIC-HPC/nbrem/hf_cache
export TRANSFORMERS_CACHE=/eagle/UIC-HPC/nbrem/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1


module use /soft/modulefiles
module load conda
module load cudatoolkit-standalone
# ==============================
# System limits
# ==============================
ulimit -n 1048576

# ==============================
# Start vLLM server
# ==============================
vllm serve Qwen/Qwen2.5-72B-Instruct \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 8192 \
    --max-num-seqs 64 \
    --port 8000 \
    --host 0.0.0.0

