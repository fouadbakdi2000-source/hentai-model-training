# Dockerfile for Anime/Hentai Model Training
# Supports: SDXL, Pony, NoobAI, Flux LoRA/Dreambooth training

# Base image with CUDA 12.1, Python 3.10, PyTorch 2.1+
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3.10-venv \
    git wget curl ca-certificates \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgl1-mesa-glx \
    libjpeg-dev libpng-dev libwebp-dev \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

# Upgrade pip
RUN python3 -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1
RUN pip3 install --no-cache-dir \
    torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121

# Install xformers
RUN pip3 install --no-cache-dir xformers==0.0.23.post1 \
    --index-url https://download.pytorch.org/whl/cu121

# Install training dependencies
RUN pip3 install --no-cache-dir \
    transformers>=4.36.0 \
    accelerate>=0.25.0 \
    diffusers>=0.25.0 \
    peft>=0.7.0 \
    safetensors>=0.4.0 \
    huggingface-hub>=0.20.0 \
    albumentations>=1.3.0 \
    opencv-python-headless>=4.8.0 \
    Pillow>=10.0.0 \
    numpy>=1.24.0 \
    pandas>=2.1.0 \
    tqdm>=4.66.0 \
    bitsandbytes>=0.41.0 \
    lion-pytorch>=0.1.0 \
    prodigyopt>=1.0.0 \
    wandb>=0.16.0 \
    tensorboard>=2.15.0 \
    rich>=13.7.0 \
    pyyaml>=6.0 \
    omegaconf>=2.3.0 \
    requests>=2.31.0 \
    aiohttp>=3.9.0 \
    python-dotenv>=1.0.0 \
    psutil>=5.9.0 \
    onnxruntime-gpu>=1.16.0 \
    scipy>=1.11.0

# Install kohya-ss/sd-scripts
RUN pip3 install --no-cache-dir \
    git+https://github.com/kohya-ss/sd-scripts.git

# Install WD14 tagger
RUN pip3 install --no-cache-dir \
    git+https://github.com/toriato/stable-diffusion-webui-wd14-tagger.git

# Install aesthetic predictor
RUN pip3 install --no-cache-dir \
    git+https://github.com/christophschuhmann/improved-aesthetic-predictor.git

# Install CLIP interrogator
RUN pip3 install --no-cache-dir \
    git+https://github.com/pharmapsychotic/clip-interrogator.git

# Create workspace
WORKDIR /workspace

# Copy project files
COPY . /workspace/

# Install project in development mode
RUN pip3 install -e .

# Create directories
RUN mkdir -p /workspace/datasets /workspace/outputs /workspace/logs /workspace/models

# Set environment variables
ENV HF_HOME=/workspace/huggingface_cache
ENV TORCH_HOME=/workspace/torch_cache
ENV WANDB_DIR=/workspace/wandb

# Default command
CMD ["bash"]

# Labels
LABEL maintainer="Hentai Model Training Team"
LABEL description="Docker image for anime/hentai LoRA/Dreambooth training"
LABEL version="1.0.0"
