# Troubleshooting Guide

Common issues and solutions for anime/hentai model training.

## Out of Memory (OOM) Errors

### Symptoms
- `CUDA out of memory` error
- Training crashes early
- System becomes unresponsive

### Solutions

1. **Reduce batch size**
```yaml
training:
  batch_size: 1
  gradient_accumulation_steps: 8  # Increase to maintain effective batch
```

2. **Enable gradient checkpointing**
```yaml
training:
  gradient_checkpointing: true
```

3. **Use 8-bit optimizer**
```yaml
training:
  optimizer: "AdamW8bit"
```

4. **Reduce resolution**
```yaml
training:
  resolution: 768  # Instead of 1024
  max_bucket_reso: 768
```

5. **Enable xFormers and SDPA**
```yaml
advanced:
  xformers: true
  sdpa: true
```

6. **Offload to CPU (last resort)**
```yaml
advanced:
  offload_optimizer: true
  offload_model: true
```

7. **Use LoFTQ initialization**
```yaml
lora:
  init_weights: "loftq"
  loftq_iter: 4
```

## Training Loss Issues

### Loss Not Decreasing

**Possible causes:**
- Learning rate too low → Increase LR (try 1e-4 for LoRA)
- Learning rate too high → Decrease LR (try 5e-5)
- Bad dataset → Check captions, filter low quality
- Wrong target modules → Verify model architecture

**Debug steps:**
1. Check sample images during training
2. Verify captions match images
3. Try overfitting on 1-2 images first
4. Check gradient norms in TensorBoard

### Loss NaN/Inf

**Solutions:**
- Reduce learning rate
- Enable gradient clipping
```yaml
advanced:
  max_grad_norm: 1.0
```
- Check for corrupted images in dataset
- Use `bf16` instead of `fp16`
```yaml
training:
  mixed_precision: "bf16"
```

### Overfitting

**Signs:**
- Training loss decreases, validation loss increases
- Generated images look like training data
- Loss plateaus early

**Solutions:**
- Reduce training steps
- Increase regularization
```yaml
training:
  noise_offset: 0.0357
  multires_noise_iterations: 6
  multires_noise_discount: 0.3
```
- Add caption dropout
```yaml
training:
  caption_dropout_rate: 0.1
  caption_tag_dropout_rate: 0.1
```
- Use lower rank
```yaml
lora:
  rank: 16
```

## Dataset Issues

### No Images Found

```bash
# Check file extensions
find ./datasets/train -type f \( -iname "*.jpg" -o -iname "*.png" -o -iname "*.webp" \) | wc -l

# Check captions
find ./datasets/train -name "*.txt" | wc -l
```

### Mismatched Captions

```bash
# Verify each image has a caption
for img in ./datasets/train/images/*; do
    cap="${img%.*}.txt"
    [ ! -f "$cap" ] && echo "Missing: $cap"
done
```

### Poor Quality Captions

- Re-run WD14 tagger with different thresholds
- Manually review and fix captions
- Use BLIP/CLIP for descriptive captions instead of tags

## Model Loading Issues

### Base Model Not Found

```bash
# Check HuggingFace access
huggingface-cli login

# Verify model ID
huggingface-cli download purplesmart.ai/pony-diffusion-v6
```

### VAE Issues

```yaml
# Use default VAE (remove custom VAE)
model:
  vae: null
```

### LoRA Not Loading

- Check file extension (`.safetensors`)
- Verify target modules match
- Check rank/alpha match training config

## Performance Issues

### Slow Training

1. **Increase DataLoader workers**
```yaml
training:
  num_workers: 8
  persistent_workers: true
  pin_memory: true
```

2. **Cache latents to disk**
```yaml
training:
  cache_latents: true
  cache_latents_to_disk: true
```

3. **Use faster sampler for validation**
```yaml
logging:
  sample_sampler: "euler"  # Faster than euler_ancestral
  sample_steps: 20
```

4. **Disable validation during training**
```yaml
dataset:
  val_data_dir: null
```

### Low GPU Utilization

- Increase batch size / gradient accumulation
- Check DataLoader bottleneck (increase workers)
- Verify `pin_memory: true`
- Use `persistent_workers: true`

## Cloud-Specific Issues

### RunPod

- **Instance won't start**: Check GPU availability, try different GPU type
- **SSH timeout**: Increase timeout, check firewall
- **Volume not persisting**: Use named volumes in template

### Vast.ai

- **Unreliable instances**: Use reliability filter > 0.9
- **Price spikes**: Set max_price lower
- **SSH key issues**: Regenerate keys in Vast.ai dashboard

### Lambda Labs

- **Instance limit reached**: Request quota increase
- **Filesystem not mounting**: Check `/lambda/nfs` exists
- **Jupyter not accessible**: Check port 8888 in security groups

## Weights & Biases Issues

### Not Logging

```bash
# Verify API key
export WANDB_API_KEY=your_key
wandb login
```

### Offline Mode

```bash
wandb offline
# Then sync later:
wandb sync wandb/latest-run
```

## Common Error Messages

| Error | Solution |
|-------|----------|
| `No module named 'xformers'` | `pip install xformers --index-url https://download.pytorch.org/whl/cu121` |
| `bitsandbytes not found` | `pip install bitsandbytes` |
| `CUDA version mismatch` | Reinstall PyTorch matching CUDA version |
| `Tokenizer too long` | Increase `keep_tokens` or reduce caption length |
| `Bucket resolution mismatch` | Check `enable_bucket` settings |
| `EMA decay must be < 1` | Set `ema_decay: 0.9999` |

## Getting Help

1. Check [GitHub Issues](https://github.com/fouadbakdi2000-source/hentai-model-training/issues)
2. Search existing issues before creating new one
3. Include:
   - Full error traceback
   - Config file (sanitized)
   - GPU model and VRAM
   - Training command used
   - Dataset size and type

## Debug Commands

```bash
# Check GPU memory
watch -n 1 nvidia-smi

# Check training logs
tail -f logs/training.log

# Verify dataset
python -c "
from scripts.utils.dataset import AnimeDataset
ds = AnimeDataset('./datasets/train')
print(f'Images: {len(ds)}')
print(f'Sample: {ds[0]}')
"

# Test model loading
python -c "
from diffusers import StableDiffusionXLPipeline
import torch
pipe = StableDiffusionXLPipeline.from_pretrained('pony-diffusion-v6', torch_dtype=torch.float16)
print('Model loaded successfully')
"
```
