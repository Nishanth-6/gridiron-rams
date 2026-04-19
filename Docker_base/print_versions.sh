#!/bin/bash

echo "===== L4T ====="
cat /etc/nv_tegra_release || true

echo ""
echo "===== CUDA ====="
dpkg -l | grep cuda || true

echo ""
echo "===== TensorRT ====="
dpkg -l | grep tensorrt || true

echo ""
echo "===== cuDNN ====="
dpkg -l | grep cudnn || true

echo ""
echo "===== Python ====="
python3 --version