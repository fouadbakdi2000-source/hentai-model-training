# Getting Started Guide

This guide will walk you through setting up and running your first anime/hentai model training.

## Prerequisites

### Hardware Requirements

| Training Type | Minimum VRAM | Recommended VRAM |
|---------------|--------------|------------------|
| LoRA (SDXL/Pony) | 8 GB | 12-16 GB |
| LoRA (Flux) | 12 GB | 24 GB |
| Dreambooth | 12 GB | 24 GB |
| Full Fine-tune | 24 GB | 48-80 GB |

### Software Requirements

- NVIDIA GPU with CUDA 12.1+
- Docker (for containerized training)
- Python 3.10+ (for local training)
- 50GB+ free disk space

## Installation

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/fouadbakdi2000-source/hentai-model-training.git
cd hentai-model-training

# Build and start
docker compose up -d --build

# Enter training container
docker compose exec trainer bash
```

### Option 2: Local Python Environment

```bash
# Clone
git clone https://github.com/fouadbakdi2000-source/hentai-model-training.git
cd hentai-model-training

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install xformers --index-url https://download.pytorch.org/whl/cu121
```

## Preparing Your Dataset

### 1. Scrape from Danbooru

```bash
# Scrape 5000 images with specific tags
python data_prep/scrape_danbooru.py \
    --tags "1girl, solo, explicit, highres" \
    --output ./datasets/raw \
    --count 5000 \
    --min-score 20 \
    --min-resolution 512
```

### 2. Auto-tag with WD14

```bash
# Generate captions for all images
python data_prep/tag_images.py \
    --input ./datasets/raw/images \
    --threshold 0.35 \
    --character-threshold 0.85
```

### 3. Filter by Quality

```bash
# Filter by aesthetic score and resolution
python data_prep/filter_dataset.py \
    --input ./datasets/raw \
    --output ./datasets/filtered \
    --min-aesthetic 5.5 \
    --min-resolution 512
```

### 4. Deduplicate

```bash
# Remove near-duplicate images
python data_prep/deduplicate.py \
    --input ./datasets/filtered \
    --output ./datasets/deduped \
    --threshold 5
```

### 5. Split Train/Val

```bash
# Split into train/validation sets
python data_prep/split_dataset.py \
    --input ./datasets/deduped \
    --output ./datasets/final \
    --val-split 0.1
```

## Training Your First LoRA

### SDXL/Pony/NoobAI/Illustrious

```bash
# Basic LoRA training
python scripts/train_lora.py \
    --config configs/lora/sdxl_pony_lora.yaml \
    --train-data-dir ./datasets/final/train \
    --val-data-dir ./datasets/final/val \
    --output-dir ./outputs/my_first_lora \
    --wandb-project anime-lora
```

### Flux LoRA

```bash
# Flux LoRA training
python scripts/train_lora.py \
    --config configs/lora/flux_lora.yaml \
    --train-data-dir ./datasets/final/train \
    --output-dir ./outputs/my_flux_lora \
    --wandb-project flux-anime-lora
```

### Customizing Training

```bash
# Override config parameters via CLI
python scripts/train_lora.py \
    --config configs/lora/sdxl_pony_lora.yaml \
    --train-data-dir ./datasets/final/train \
    --output-dir ./outputs/custom_lora \
    --max-train-steps 4000 \
    --learning-rate 5e-5 \
    --rank 64 \
    --batch-size 2 \
    --mixed-precision bf16
```

## Training Dreambooth

```bash
# Prepare instance images (5-30 images of your character/concept)
mkdir -p ./datasets/instance
# Put your images in ./datasets/instance with .txt captions

# Train Dreambooth
python scripts/train_dreambooth.py \
    --config configs/dreambooth/sdxl_dreambooth.yaml \
    --instance-dir ./datasets/instance \
    --instance-prompt "illustration of tok character" \
    --class-prompt "illustration of anime girl" \
    --output-dir ./outputs/my_dreambooth
```

## Monitoring Training

### Weights & Biases

```bash
# Set your API key
export WANDB_API_KEY=your_key_here

# View at https://wandb.ai/your-username/anime-lora-training
```

### TensorBoard

```bash
# Local
tensorboard --logdir ./logs

# Docker
docker compose up tensorboard
# Open http://localhost:6006
```

### Jupyter Lab (Docker)

```bash
docker compose up jupyter
# Open http://localhost:8888 (token: hentai-training)
```

## Using Your Trained Model

### Loading LoRA in ComfyUI

1. Copy `outputs/my_lora_final.safetensors` to `ComfyUI/models/loras/`
2. In ComfyUI, add **Load LoRA** node
3. Select your LoRA and set strength (0.7-1.0)

### Loading LoRA in Automatic1111

1. Copy to `stable-diffusion-webui/models/Lora/`
2. Add `<lora:my_lora:0.8>` to your prompt

### Loading in Python

```python
from diffusers import StableDiffusionXLPipeline
import torch

pipe = StableDiffusionXLPipeline.from_pretrained(
    "pony-diffusion-v6",
    torch_dtype=torch.float16
).to("cuda")

pipe.load_lora_weights("./outputs/my_lora_final.safetensors")

image = pipe("masterpiece, best quality, 1girl, solo").images[0]
image.save("generated.png")
```

## Cloud Training

### RunPod

```bash
# Install runpodctl
pip install runpodctl

# Deploy
runpodctl create -f cloud/runpod/runpod.yaml \
    --gpu-type "RTX 3090" \
    --env WANDB_API_KEY=your_key \
    --env HF_TOKEN=your_token
```

### Vast.ai

```bash
# Install vastai
pip install vastai

# Create instance
vastai create instance cloud/vastai/vastai.yaml \
    --gpu-name "RTX 3090" --max-price 0.50
```

### Lambda Labs

```bash
# Install lambda
pip install lambda-labs

# Launch
lambda launch cloud/lambda/lambda.yaml \
    --instance-type gpu_1x_a100 --region us-east-1
```

## Next Steps

- Read [Config Reference](config_reference.md) for all configuration options
- Check [Best Practices](best_practices.md) for training tips
- See [Troubleshooting](troubleshooting.md) for common issues

## Support

- GitHub Issues: https://github.com/fouadbakdi2000-source/hentai-model-training/issues
- Discussions: https://github.com/fouadbakdi2000-source/hentai-model-training/discussions
