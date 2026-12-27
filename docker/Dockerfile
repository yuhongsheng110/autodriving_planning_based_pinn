# Shared PyTorch training environment (CUDA 12.1 runtime bundled via PyPI)
# Base: Ubuntu 22.04.  PyTorch 2.4.0 is installed from PyPI (CUDA 12.1 build
# with nvidia-* runtime wheels), which works on the GTX 1650 (sm_75) / driver
# 566.x of this machine without needing the CUDA toolkit in the image.
FROM ubuntu:22.04

ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    TZ=Asia/Shanghai

# --- system packages (fast CN mirror) --------------------------------------
RUN sed -i "s@http://archive.ubuntu.com/ubuntu@http://${APT_MIRROR}/ubuntu@g; \
            s@http://security.ubuntu.com/ubuntu@http://${APT_MIRROR}/ubuntu@g" \
        /etc/apt/sources.list \
    && printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80-retries \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates git curl python3 python3-pip python3-dev \
        libgomp1 libglib2.0-0 libgl1 tzdata \
    && rm -rf /var/lib/apt/lists/*

# --- python packages --------------------------------------------------------
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && python3 -c "import torch, numpy, scipy, matplotlib; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"

WORKDIR /workspace
CMD ["/bin/bash"]
