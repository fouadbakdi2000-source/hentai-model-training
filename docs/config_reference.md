# Configuration Reference

Complete reference for all configuration options in YAML config files.

## Model Configuration

```yaml
model:
  base_model: "pony-diffusion-v6"  # HuggingFace model ID or local path
  model_type: "sdxl"              # sdxl, flux
  vae: "sdxl_vae.safetensors"     # Optional custom VAE
  revision: "main"                # Model revision/branch
  guidance_embedding: true          # Flux only
  guidance_scale: 3.5               # Flux only
```

### Supported Base Models

| Model | model_type | base_model |
|-------|------------|------------|
| Pony Diffusion V6 | sdxl | purplesmart.ai/pony-diffusion-v6 |
| NoobAI XL | sdxl | NoobAI/NoobAI-XL |
| Illustrious XL | sdxl | OnomaAIResearch/Illustrious-XL |
| SDXL Base | sdxl | stabilityai/stable-diffusion-xl-base-1.0 |
| Flux.1 Dev | flux | black-forest-labs/FLUX.1-dev |
| Flux.1 Schnell | flux | black-forest-labs/FLUX.1-schnell |

## LoRA Configuration

```yaml
lora:
  rank: 32                    # LoRA dimension (16, 32, 64, 128)
  alpha: 32                   # LoRA alpha (usually = rank)
  dropout: 0.0                # Dropout rate
  target_modules:             # Modules to apply LoRA
    - "to_q"
    - "to_k"
    - "to_v"
    - "to_out.0"
    - "ff.net.0.proj"
    - "ff.net.2"
    - "proj_in"
    - "proj_out"
  rank_pattern: {}            # Per-module rank override
  alpha_pattern: {}           # Per-module alpha override
  network_type: "lora"       # lora, lokr, loha, ia3
  scale: 1.0                  # LoRA scaling factor
  init_weights: "gaussian"   # gaussian, loftq
  loftq_iter: 4               # LoFTQ iterations
```

### Target Modules by Model

**SDXL/Pony/NoobAI/Illustrious:**
```yaml
target_modules:
  - "to_q"
  - "to_k"
  - "to_v"
  - "to_out.0"
  - "ff.net.0.proj"
  - "ff.net.2"
  - "proj_in"
  - "proj_out"
```

**Flux:**
```yaml
target_modules:
  - "double_blocks.*.img_attn.qkv"
  - "double_blocks.*.img_attn.proj"
  - "double_blocks.*.txt_attn.qkv"
  - "double_blocks.*.txt_attn.proj"
  - "double_blocks.*.img_mlp.0"
  - "double_blocks.*.img_mlp.2"
  - "double_blocks.*.txt_mlp.0"
  - "double_blocks.*.txt_mlp.2"
  - "single_blocks.*.linear1"
  - "single_blocks.*.linear2"
```

### Rank Guidelines

| Rank | Use Case | VRAM (SDXL) |
|------|----------|-------------|
| 16 | Dreambooth, style | ~8 GB |
| 32 | General LoRA (recommended) | ~10 GB |
| 64 | High capacity, complex concepts | ~14 GB |
| 128 | Maximum capacity | ~20 GB |

## Training Configuration

```yaml
training:
  batch_size: 1                       # Batch size per GPU
  gradient_accumulation_steps: 4      # Effective batch = batch_size * grad_accum
  max_train_steps: 2000               # Total training steps
  
  learning_rate: 1e-4                 # Base learning rate
  lr_scheduler: "cosine_with_restarts" # constant, cosine, cosine_with_restarts, polynomial
  lr_warmup_steps: 100                # Warmup steps
  lr_num_cycles: 1                    # Cosine cycles
  lr_power: 1.0                       # Polynomial power
  
  optimizer: "AdamW8bit"             # AdamW, AdamW8bit, AdamW32bit, Adafactor, Lion, Prodigy
  optimizer_args:
    betas: [0.9, 0.999]
    eps: 1e-8
    weight_decay: 0.01
  
  mixed_precision: "bf16"            # no, fp16, bf16
  gradient_checkpointing: true        # Save memory
  
  cache_latents: true                 # Cache VAE latents to disk
  cache_latents_to_disk: true
  
  resolution: 1024                    # Training resolution
  enable_bucket: true                 # Aspect ratio bucketing
  min_bucket_reso: 256
  max_bucket_reso: 1024
  base_reso: 1024
  bucket_no_upscale: true
  bucket_reso_steps: 64
  
  num_workers: 4                      # DataLoader workers
  persistent_workers: true
  pin_memory: true
  
  noise_offset: 0.0                   # Noise offset for better quality
  multires_noise_iterations: 0        # Multi-resolution noise
  multires_noise_discount: 0.3
  
  prior_preservation: false           # Dreambooth only
  prior_loss_weight: 1.0
  
  caption_extension: ".txt"
  shuffle_caption: true
  keep_tokens: 1                      # Keep first N tokens fixed
  caption_dropout_rate: 0.0
  caption_dropout_every_n_epochs: 0
  caption_tag_dropout_rate: 0.0
  
  seed: 42
```

### Learning Rate Guidelines

| Model | LoRA LR | Dreambooth LR | Full Fine-tune LR |
|-------|---------|---------------|-------------------|
| SDXL/Pony | 1e-4 | 1e-5 | 1e-6 |
| NoobAI | 8e-5 | 5e-6 | 5e-7 |
| Flux | 5e-5 | 1e-5 | 1e-6 |
| Illustrious | 1e-4 | 1e-5 | 1e-6 |

### Optimizer Comparison

| Optimizer | VRAM | Speed | Quality | Best For |
|-----------|------|-------|---------|----------|
| AdamW8bit | Low | Fast | Good | Most cases |
| AdamW | High | Fast | Best | Full fine-tune |
| Lion | Low | Fast | Good | Low VRAM |
| Prodigy | Medium | Slow | Best | Hands-off training |
| Adafactor | Lowest | Slow | Good | Extreme low VRAM |

## Logging Configuration

```yaml
logging:
  output_dir: "./outputs"           # Checkpoint output directory
  logging_dir: "./logs"             # TensorBoard logs
  
  wandb: true                        # Enable Weights & Biases
  wandb_project: "anime-lora-training"
  wandb_run_name: null               # Auto-generated if null
  
  tensorboard: true                  # Enable TensorBoard
  
  log_level: "INFO"                 # DEBUG, INFO, WARNING, ERROR
  log_every_n_steps: 10
  
  save_every_n_steps: 500            # Checkpoint interval
  save_every_n_epochs: null
  save_last_n_steps: 0
  save_last_n_epochs: 1
  save_precision: "bf16"            # fp16, bf16, fp32
  save_model_as: "safetensors"      # safetensors, pytorch
  
  sample_every_n_steps: 500          # Sample generation interval
  sample_every_n_epochs: null
  sample_prompts:
    - "masterpiece, best quality, 1girl, solo"
  sample_negative_prompt: "lowres, bad anatomy..."
  sample_sampler: "euler_ancestral"  # euler, euler_ancestral, dpmpp_2m, etc.
  sample_steps: 30
  sample_cfg: 7.0
  sample_width: 1024
  sample_height: 1024
  sample_seed: 42
  sample_batch_size: 1
  
  save_state: false                  # Save optimizer state for resume
  save_state_on_train_end: false
```

## Advanced Configuration

```yaml
advanced:
  gradient_accumulation_steps: 4
  max_grad_norm: 1.0                 # Gradient clipping
  ema_decay: 0.9999                  # EMA decay
  ema_start_step: 0                  # Start EMA at step
  
  xformers: true                     # Enable xFormers attention
  sdpa: true                         # Enable SDPA (PyTorch 2.0+)
  
  train_blocks: "all"               # all, attn, ffn, none
  
  additional_networks: []            # Additional LoRA networks
  
  offload_optimizer: false           # Offload optimizer to CPU
  offload_model: false               # Offload model to CPU
  
  block_swap: null                   # Flux: blocks to swap to CPU
```

## Dataset Configuration

```yaml
dataset:
  train_data_dir: "./datasets/train"
  val_data_dir: "./datasets/val"
  
  caption_extension: ".txt"
  caption_dropout_rate: 0.0
  caption_tag_dropout_rate: 0.0
  
  random_crop: false
  random_flip: false
  color_aug: false
  
  enable_bucket: true
  min_bucket_reso: 256
  max_bucket_reso: 1024
  base_reso: 1024
  bucket_no_upscale: true
  bucket_reso_steps: 64
```

## CLI Override Priority

CLI arguments override config file values:

```bash
# These override config values
--max-train-steps 4000
--learning-rate 5e-5
--batch-size 2
--rank 64
--alpha 64
--mixed-precision bf16
--output-dir ./outputs/custom
```

## Example Configs

See `configs/lora/` and `configs/dreambooth/` for ready-to-use configurations.
