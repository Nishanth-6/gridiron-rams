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
# docker build -f Dockerfile -t jetson-jp62_new ../..
# `docker build .` from `pipeline/engines` will not work because Docker
# cannot copy the sibling `Training/...` folders outside that local context.
COPY pipeline/engines/req.txt /tmp/requirements.txt

# Replace the old pip install with your working Jetson index:
RUN pip3 install --no-cache-dir \
    torch==2.8.0 \
    torchvision==0.23.0 \
    torchaudio==2.8.0 \
    torch-tensorrt==2.8.0 \
    --index-url https://pypi.jetson-ai-lab.io/jp6/cu126

RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

COPY pipeline/engines /project/pipeline/engines
COPY Training/Gemma_model/TensorRt_Engine_Gemma /project/Training/Gemma_model/TensorRt_Engine_Gemma
COPY Training/Whisper_check/TensorRt_Engine_Whisper /project/Training/Whisper_check/TensorRt_Engine_Whisper
WORKDIR /project/pipeline/engines


ENV PATH="/usr/src/tensorrt/bin:${PATH}"

COPY pipeline/engines/start_servers.sh /usr/local/bin/start_servers.sh
RUN chmod +x /usr/local/bin/start_servers.sh

ENV PATH="/usr/src/tensorrt/bin:${PATH}"

CMD ["/usr/local/bin/start_servers.sh"]
