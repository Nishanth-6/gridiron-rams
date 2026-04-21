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

COPY req.txt /tmp/requirements.txt

# Replace the old pip install with your working Jetson index:
RUN pip3 install --no-cache-dir \
    torch==2.8.0 \
    torchvision==0.23.0 \
    torchaudio==2.8.0 \
    torch-tensorrt==2.8.0 \
    --index-url https://pypi.jetson-ai-lab.io/jp6/cu126

RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

COPY . /project
WORKDIR /project


ENV PATH="/usr/src/tensorrt/bin:${PATH}"

COPY start_servers.sh /usr/local/bin/start_servers.sh
RUN chmod +x /usr/local/bin/start_servers.sh

ENV PATH="/usr/src/tensorrt/bin:${PATH}"

CMD ["/usr/local/bin/start_servers.sh"]