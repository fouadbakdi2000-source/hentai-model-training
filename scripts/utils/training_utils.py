#!/usr/bin/env python3
"""
Training utilities for LoRA, Dreambooth, and full fine-tuning
"""

import os
import sys
import torch
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


def setup_training(config: Dict[str, Any]):
    """Setup training environment and return trainer object"""
    
    # Set seed
    seed = config.get('training', {}).get('seed', 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Determine model type
    model_type = config.get('model', {}).get('model_type', 'sdxl')
    
    if model_type == 'sdxl':
        from scripts.utils.sdxl_trainer import SDXLTrainer
        trainer = SDXLTrainer(config)
    elif model_type == 'flux':
        from scripts.utils.flux_trainer import FluxTrainer
        trainer = FluxTrainer(config)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    return trainer


def run_training(trainer, config: Dict[str, Any]):
    """Run the training loop"""
    trainer.train()
    trainer.save_final_model()


class BaseTrainer:
    """Base trainer class"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.setup_model()
        self.setup_optimizer()
        self.setup_dataloader()
        self.setup_logging()
    
    def setup_model(self):
        raise NotImplementedError
    
    def setup_optimizer(self):
        raise NotImplementedError
    
    def setup_dataloader(self):
        raise NotImplementedError
    
    def setup_logging(self):
        # Setup wandb
        if self.config.get('logging', {}).get('wandb', False):
            import wandb
            wandb.init(
                project=self.config['logging'].get('wandb_project', 'anime-lora'),
                name=self.config['logging'].get('wandb_run_name'),
                config=self.config
            )
        
        # Setup tensorboard
        if self.config.get('logging', {}).get('tensorboard', False):
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.config['logging'].get('logging_dir', './logs'))
    
    def train(self):
        raise NotImplementedError
    
    def save_final_model(self):
        raise NotImplementedError
    
    def log(self, metrics: Dict[str, float], step: int):
        if hasattr(self, 'writer'):
            for k, v in metrics.items():
                self.writer.add_scalar(k, v, step)
        if self.config.get('logging', {}).get('wandb', False):
            import wandb
            wandb.log(metrics, step=step)


class SDXLTrainer(BaseTrainer):
    """SDXL/Pony/NoobAI/Illustrious LoRA Trainer"""
    
    def setup_model(self):
        from diffusers import StableDiffusionXLPipeline, AutoencoderKL
        from peft import LoraConfig, get_peft_model
        
        model_config = self.config['model']
        lora_config = self.config['lora']
        training_config = self.config['training']
        
        # Load base model
        base_model = model_config['base_model']
        
        # Load pipeline
        self.pipeline = StableDiffusionXLPipeline.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16 if training_config.get('mixed_precision') == 'bf16' else torch.float16,
            use_safetensors=True,
            variant="fp16" if training_config.get('mixed_precision') == 'fp16' else None
        ).to(self.device)
        
        # Load VAE if specified
        if model_config.get('vae'):
            self.pipeline.vae = AutoencoderKL.from_pretrained(
                model_config['vae'],
                torch_dtype=torch.bfloat16 if training_config.get('mixed_precision') == 'bf16' else torch.float16
            ).to(self.device)
        
        # Enable gradient checkpointing
        if training_config.get('gradient_checkpointing', True):
            self.pipeline.unet.enable_gradient_checkpointing()
            self.pipeline.text_encoder.enable_gradient_checkpointing()
            self.pipeline.text_encoder_2.enable_gradient_checkpointing()
        
        # Enable xFormers
        if self.config.get('advanced', {}).get('xformers', True):
            try:
                self.pipeline.enable_xformers_memory_efficient_attention()
            except:
                pass
        
        # Setup LoRA
        target_modules = lora_config.get('target_modules', [
            "to_q", "to_k", "to_v", "to_out.0",
            "ff.net.0.proj", "ff.net.2", "proj_in", "proj_out"
        ])
        
        peft_config = LoraConfig(
            r=lora_config.get('rank', 32),
            lora_alpha=lora_config.get('alpha', 32),
            lora_dropout=lora_config.get('dropout', 0.0),
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        # Apply LoRA to UNet
        self.pipeline.unet = get_peft_model(self.pipeline.unet, peft_config)
        self.pipeline.unet.print_trainable_parameters()
        
        # Freeze other parameters
        self.pipeline.vae.requires_grad_(False)
        self.pipeline.text_encoder.requires_grad_(False)
        self.pipeline.text_encoder_2.requires_grad_(False)
    
    def setup_optimizer(self):
        training_config = self.config['training']
        
        # Get trainable parameters
        trainable_params = [p for p in self.pipeline.unet.parameters() if p.requires_grad]
        
        # Optimizer
        optimizer_name = training_config.get('optimizer', 'AdamW8bit')
        lr = training_config.get('learning_rate', 1e-4)
        
        if optimizer_name == 'AdamW8bit':
            import bitsandbytes as bnb
            self.optimizer = bnb.optim.AdamW8bit(
                trainable_params,
                lr=lr,
                betas=training_config.get('optimizer_args', {}).get('betas', [0.9, 0.999]),
                eps=training_config.get('optimizer_args', {}).get('eps', 1e-8),
                weight_decay=training_config.get('optimizer_args', {}).get('weight_decay', 0.01)
            )
        elif optimizer_name == 'AdamW':
            self.optimizer = torch.optim.AdamW(
                trainable_params,
                lr=lr,
                betas=training_config.get('optimizer_args', {}).get('betas', [0.9, 0.999]),
                eps=training_config.get('optimizer_args', {}).get('eps', 1e-8),
                weight_decay=training_config.get('optimizer_args', {}).get('weight_decay', 0.01)
            )
        elif optimizer_name == 'Lion':
            from lion_pytorch import Lion
            self.optimizer = Lion(
                trainable_params,
                lr=lr,
                weight_decay=training_config.get('optimizer_args', {}).get('weight_decay', 0.01)
            )
        elif optimizer_name == 'Prodigy':
            from prodigyopt import Prodigy
            self.optimizer = Prodigy(
                trainable_params,
                lr=lr,
                weight_decay=training_config.get('optimizer_args', {}).get('weight_decay', 0.01)
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        # Scheduler
        from diffusers.optimization import get_scheduler
        
        max_steps = training_config.get('max_train_steps', 2000)
        warmup_steps = training_config.get('lr_warmup_steps', 100)
        
        self.lr_scheduler = get_scheduler(
            training_config.get('lr_scheduler', 'cosine_with_restarts'),
            optimizer=self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max_steps,
            num_cycles=training_config.get('lr_num_cycles', 1),
            power=training_config.get('lr_power', 1.0)
        )
    
    def setup_dataloader(self):
        from torch.utils.data import DataLoader
        from scripts.utils.dataset import AnimeDataset
        
        dataset_config = self.config['dataset']
        training_config = self.config['training']
        
        train_dataset = AnimeDataset(
            data_dir=dataset_config['train_data_dir'],
            resolution=training_config.get('resolution', 1024),
            caption_extension=dataset_config.get('caption_extension', '.txt'),
            enable_bucket=training_config.get('enable_bucket', True),
            min_bucket_reso=training_config.get('min_bucket_reso', 256),
            max_bucket_reso=training_config.get('max_bucket_reso', 1024),
            base_reso=training_config.get('base_reso', 1024),
            bucket_no_upscale=training_config.get('bucket_no_upscale', True),
            bucket_reso_steps=training_config.get('bucket_reso_steps', 64),
            random_crop=dataset_config.get('random_crop', False),
            random_flip=dataset_config.get('random_flip', False),
            color_aug=dataset_config.get('color_aug', False),
            shuffle_caption=dataset_config.get('shuffle_caption', True),
            keep_tokens=dataset_config.get('keep_tokens', 1),
            caption_dropout_rate=dataset_config.get('caption_dropout_rate', 0.0),
            caption_tag_dropout_rate=dataset_config.get('caption_tag_dropout_rate', 0.0),
        )
        
        self.train_dataloader = DataLoader(
            train_dataset,
            batch_size=training_config.get('batch_size', 1),
            shuffle=True,
            num_workers=training_config.get('num_workers', 4),
            persistent_workers=training_config.get('persistent_workers', True),
            pin_memory=training_config.get('pin_memory', True),
            collate_fn=train_dataset.collate_fn
        )
        
        # Validation dataloader
        if dataset_config.get('val_data_dir'):
            val_dataset = AnimeDataset(
                data_dir=dataset_config['val_data_dir'],
                resolution=training_config.get('resolution', 1024),
                caption_extension=dataset_config.get('caption_extension', '.txt'),
                enable_bucket=training_config.get('enable_bucket', True),
                min_bucket_reso=training_config.get('min_bucket_reso', 256),
                max_bucket_reso=training_config.get('max_bucket_reso', 1024),
                base_reso=training_config.get('base_reso', 1024),
                bucket_no_upscale=training_config.get('bucket_no_upscale', True),
                bucket_reso_steps=training_config.get('bucket_reso_steps', 64),
                random_crop=False,
                random_flip=False,
                color_aug=False,
                shuffle_caption=False,
            )
            self.val_dataloader = DataLoader(
                val_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=2,
                pin_memory=True
            )
        else:
            self.val_dataloader = None
    
    def train(self):
        from accelerate import Accelerator
        from tqdm import tqdm
        
        accelerator = Accelerator(
            mixed_precision=self.config['training'].get('mixed_precision', 'bf16'),
            gradient_accumulation_steps=self.config['training'].get('gradient_accumulation_steps', 4),
            log_with="wandb" if self.config.get('logging', {}).get('wandb', False) else None,
            project_dir=self.config['logging'].get('output_dir', './outputs')
        )
        
        # Prepare
        self.pipeline.unet, self.optimizer, self.train_dataloader, self.lr_scheduler = accelerator.prepare(
            self.pipeline.unet, self.optimizer, self.train_dataloader, self.lr_scheduler
        )
        
        # Training loop
        max_steps = self.config['training'].get('max_train_steps', 2000)
        save_every = self.config['logging'].get('save_every_n_steps', 500)
        sample_every = self.config['logging'].get('sample_every_n_steps', 500)
        log_every = self.config['logging'].get('log_every_n_steps', 10)
        
        progress_bar = tqdm(range(max_steps), disable=not accelerator.is_local_main_process)
        global_step = 0
        
        self.pipeline.unet.train()
        
        for epoch in range(1000):  # Large number, will break at max_steps
            for batch in self.train_dataloader:
                with accelerator.accumulate(self.pipeline.unet):
                    # Forward pass
                    loss = self.training_step(batch)
                    
                    # Backward
                    accelerator.backward(loss)
                    
                    # Gradient clipping
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(
                            self.pipeline.unet.parameters(),
                            self.config['advanced'].get('max_grad_norm', 1.0)
                        )
                    
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                
                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    
                    # Logging
                    if global_step % log_every == 0:
                        self.log({"train/loss": loss.item(), "train/lr": self.lr_scheduler.get_last_lr()[0]}, global_step)
                    
                    # Save checkpoint
                    if global_step % save_every == 0:
                        self.save_checkpoint(global_step)
                    
                    # Sample generation
                    if sample_every and global_step % sample_every == 0:
                        self.generate_samples(global_step)
                    
                    if global_step >= max_steps:
                        break
            
            if global_step >= max_steps:
                break
        
        progress_bar.close()
        accelerator.wait_for_everyone()
    
    def training_step(self, batch):
        """Single training step"""
        # This is a simplified version - actual implementation would use the SDXL training loop
        # with proper noise scheduling, latents encoding, etc.
        pass
    
    def save_checkpoint(self, step: int):
        """Save LoRA checkpoint"""
        output_dir = self.config['logging']['output_dir']
        output_name = self.config['logging'].get('output_name', 'lora')
        
        save_path = os.path.join(output_dir, f"{output_name}_step_{step}.safetensors")
        
        # Save LoRA weights
        self.pipeline.unet.save_pretrained(save_path)
        
        print(f"Saved checkpoint: {save_path}")
    
    def save_final_model(self):
        """Save final LoRA model"""
        output_dir = self.config['logging']['output_dir']
        output_name = self.config['logging'].get('output_name', 'lora')
        
        save_path = os.path.join(output_dir, f"{output_name}_final.safetensors")
        self.pipeline.unet.save_pretrained(save_path)
        
        print(f"Saved final model: {save_path}")
    
    def generate_samples(self, step: int):
        """Generate sample images"""
        # Implementation for sample generation during training
        pass


class FluxTrainer(BaseTrainer):
    """Flux LoRA Trainer"""
    
    def setup_model(self):
        # Flux-specific model setup
        pass
    
    def setup_optimizer(self):
        pass
    
    def setup_dataloader(self):
        pass
    
    def train(self):
        pass
    
    def save_final_model(self):
        pass
