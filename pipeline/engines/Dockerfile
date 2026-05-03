FROM nvcr.io/nvidia/l4t-jetpack:r36.4.0
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    bash \
    sudo \
    curl \
    python3 \
    python3-pip \
    pciutils \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Build from this folder using the repo root as the build context:
#   docker build -f pipeline/engines/Dockerfile -t pipeline-engines .
# (compose handles this — see docker-compose.yml `engines.build`).
COPY pipeline/engines/req.txt /tmp/requirements.txt

RUN pip3 install --no-cache-dir \
    torch==2.8.0 \
    torchvision==0.23.0 \
    torchaudio==2.8.0 \
    torch-tensorrt==2.8.0 \
    --index-url https://pypi.jetson-ai-lab.io/jp6/cu126

RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

COPY pipeline/engines /project/pipeline/engines
WORKDIR /project/pipeline/engines

ENV PATH="/usr/src/tensorrt/bin:${PATH}"
# Make ``settings`` and ``prompts`` importable from the build/ subdirs.
ENV PYTHONPATH="/project/pipeline/engines"

CMD ["python3", "/project/pipeline/engines/start_servers.py"]
