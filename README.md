# 🎨 Hentai Model Training Repository

A comprehensive, production-ready repository for training anime/hentai LoRA, Dreambooth, and full fine-tuning models on SDXL, Pony Diffusion, NoobAI, Flux, and Illustrious.

## ✨ Features

- **Multiple Model Support**: SDXL, Pony Diffusion V6, NoobAI XL, Flux.1 Dev/Schnell, Illustrious XL
- **Training Methods**: LoRA, LoKr, LoHa, IA3, Dreambooth, Full Fine-tuning
- **Data Pipeline**: Automated scraping, tagging (WD14), filtering, captioning, deduplication
- **Cloud Ready**: Docker, RunPod, Vast.ai, Lambda Labs deployment configs
- **Monitoring**: Weights & Biases, TensorBoard, Jupyter Lab integration
- **Optimized**: 8-bit AdamW, gradient checkpointing, xFormers, bucketing, mixed precision

## 🚀 Quick Start

### Local Training (Docker)
```bash
# Clone and build
cd hentai-model-training
docker compose up -d --build

docker compose exec trainer bash

# Train a LoRA
python train_lora.py --config configs/lora/sdxl_pony_lora.yaml \
    --dataset ./datasets/my_dataset \
    --output ./outputs/my_lora
```

### Cloud Training (RunPod)
```bash
# Install runpodctl
pip install runpodctl

# Deploy
runpodctl create -f cloud/runpod/runpod.yaml \
    --gpu-type "RTX 3090" \
    --env WANDB_API_KEY=your_key \
    --env HF_TOKEN=your_token
```

## 📁 Repository Structure
```
hentai-model-training/
├── configs/
│   ├── lora/           # LoRA configs (SDXL, Pony, Flux, NoobAI)
│   ├── dreambooth/     # Dreambooth configs
│   └── full_finetune/  # Full fine-tune configs
├── scripts/
│   ├── train_lora.py           # Main LoRA training script
│   ├── train_dreambooth.py     # Dreambooth training script
│   ├── train_full_finetune.py  # Full fine-tuning script
│   └── utils/                  # Utility scripts
├── data_prep/
│   ├── scrape_danbooru.py      # Danbooru dataset scraper
│   ├── scrape_pixiv.py         # Pixiv dataset scraper
│   ├── tag_images.py           # WD14 auto-tagging
│   ├── caption_images.py       # BLIP/CLIP captioning
│   ├── filter_dataset.py       # Quality/aesthetic filtering
│   ├── split_dataset.py        # Train/val/test split
│   └── deduplicate.py          # Perceptual deduplication
├── cloud/
│   ├── runpod/       # RunPod deployment
│   ├── vastai/       # Vast.ai deployment
│   └── lambda/       # Lambda Labs deployment
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
└── docs/
    ├── getting_started.md
    ├── config_reference.md
    ├── troubleshooting.md
    └── best_practices.md
```

## ⚙️ Configuration

All training is configured via YAML files in `configs/`. Key configurations:

| Model | Config | Best For |
|-------|--------|----------|
| Pony Diffusion V6 | `configs/lora/sdxl_pony_lora.yaml` | General anime/hentai |
| NoobAI XL | `configs/lora/noobai_lora.yaml` | High quality anime |
| Flux.1 Dev | `configs/lora/flux_lora.yaml` | Modern, detailed anime |
| Illustrious XL | `configs/lora/illustrious_lora.yaml` | Artistic styles |
| Dreambooth | `configs/dreambooth/sdxl_dreambooth.yaml` | Character/style training |

## 📊 Data Preparation Pipeline

```bash
# 1. Scrape dataset
python data_prep/scrape_danbooru.py --tags "1girl, solo, explicit" --count 5000

# 2. Auto-tag with WD14
python data_prep/tag_images.py --input ./datasets/raw --threshold 0.35

# 3. Filter by quality/aesthetics
python data_prep/filter_dataset.py --input ./datasets/tagged \
    --min-aesthetic 5.5 --min-resolution 512

# 4. Split train/val
python data_prep/split_dataset.py --input ./datasets/filtered --val-split 0.1
```

## 🏃 Training Commands

### LoRA Training
```bash
# SDXL/Pony/NoobAI
python scripts/train_lora.py \
    --config configs/lora/sdxl_pony_lora.yaml \
    --train-data-dir ./datasets/train \
    --output-dir ./outputs/my_lora \
    --wandb-project anime-lora

# Flux
python scripts/train_lora.py \
    --config configs/lora/flux_lora.yaml \
    --train-data-dir ./datasets/train \
    --output-dir ./outputs/my_flux_lora
```

### Dreambooth
```bash
python scripts/train_dreambooth.py \
    --config configs/dreambooth/sdxl_dreambooth.yaml \
    --instance-dir ./datasets/instance \
    --instance-prompt "photo of ohwx woman" \
    --class-prompt "photo of woman" \
    --output-dir ./outputs/my_dreambooth
```

## 📈 Monitoring

- **Weights & Biases**: Automatic logging (set `WANDB_API_KEY`)
- **TensorBoard**: `tensorboard --logdir ./logs`
- **Jupyter Lab**: Available in Docker (`localhost:8888`)

## 💾 Model Checkpoints

Checkpoints saved as `.safetensors` in `outputs/`:
- `*_last.safetensors` - Last checkpoint
- `*_best.safetensors` - Best validation loss
- `*_step_XXXX.safetensors` - Step checkpoints

## 🔧 Requirements

- NVIDIA GPU (8GB+ VRAM for LoRA, 24GB+ for full fine-tune)
- CUDA 12.1+
- Python 3.10+
- 50GB+ disk space

## 📚 Documentation

- [Getting Started](docs/getting_started.md)
- [Config Reference](docs/config_reference.md)
- [Best Practices](docs/best_practices.md)
- [Troubleshooting](docs/troubleshooting.md)

## ⚠️ Disclaimer

This repository is for educational and research purposes. Users are responsible for:
- Complying with platform Terms of Service
- Respecting copyright and artist rights
- Following local laws and regulations
- Ethical use of generated content

## 📄 License

MIT License - See [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) - Training scripts
- [Toriato/WD14 Tagger](https://github.com/toriato/stable-diffusion-webui-wd14-tagger) - Auto-tagging
- [Pony Diffusion](https://huggingface.co/purplesmart.ai/pony-diffusion-v6) - Base model
- [NoobAI](https://huggingface.co/NoobAI/NoobAI-XL) - Base model
- [Flux](https://huggingface.co/black-forest-labs/FLUX.1-dev) - Base model
- [Illustrious](https://huggingface.co/OnomaAIResearch/Illustrious-XL) - Base model

---

**Made with ❤️ for the anime AI community**
