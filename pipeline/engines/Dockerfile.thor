# AGX Thor variant. For Jetson (Orin/Nano) see ./Dockerfile.
# NGC PyTorch ships PyTorch, TensorRT, torch-tensorrt, CUDA, cuDNN preinstalled
# and version-matched for Thor (sm_110)
FROM nvcr.io/nvidia/pytorch:25.08-py3
ENV DEBIAN_FRONTEND=noninteractive

# libsndfile1 is required by the `soundfile` package.
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    pciutils \
    && rm -rf /var/lib/apt/lists/*

# Build from this folder using the repo root as the build context:
#   docker build -f pipeline/engines/Dockerfile.thor -t pipeline-engines .
# (compose handles this, see docker-compose.yml `engines.build`).
COPY pipeline/engines/req.thor.txt /tmp/requirements.txt

RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY pipeline/engines /project/pipeline/engines
WORKDIR /project/pipeline/engines

ENV PATH="/usr/src/tensorrt/bin:${PATH}"
# Make ``settings`` and ``prompts`` importable from the build/ subdirs.
ENV PYTHONPATH="/project/pipeline/engines"

CMD ["python3", "/project/pipeline/engines/start_servers.py"]
