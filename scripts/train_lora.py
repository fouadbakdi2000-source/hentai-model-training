#!/usr/bin/env python3
"""
LoRA Training Script for Anime/Hentai Models
Supports: SDXL, Pony Diffusion, NoobAI, Flux, Illustrious
"""

import argparse
import os
import sys
import yaml
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.utils.training_utils import setup_training, run_training


def parse_args():
    parser = argparse.ArgumentParser(description="Train LoRA for anime/hentai models")
    
    # Config
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    
    # Data
    parser.add_argument("--train-data-dir", type=str, required=True,
                        help="Directory containing training images and captions")
    parser.add_argument("--val-data-dir", type=str, default=None,
                        help="Directory containing validation images")
    
    # Output
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for checkpoints")
    parser.add_argument("--output-name", type=str, default=None,
                        help="Name for the output LoRA file")
    
    # Model
    parser.add_argument("--base-model", type=str, default=None,
                        help="Override base model from config")
    parser.add_argument("--vae", type=str, default=None,
                        help="Override VAE from config")
    
    # Training overrides
    parser.add_argument("--max-train-steps", type=int, default=None,
                        help="Override max train steps")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--rank", type=int, default=None,
                        help="Override LoRA rank")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Override LoRA alpha")
    
    # Precision
    parser.add_argument("--mixed-precision", type=str, choices=["no", "fp16", "bf16"],
                        default=None, help="Override mixed precision")
    
    # Logging
    parser.add_argument("--wandb-project", type=str, default=None,
                        help="Weights & Biases project name")
    parser.add_argument("--wandb-run-name", type=str, default=None,
                        help="Weights & Biases run name")
    parser.add_argument("--log-dir", type=str, default=None,
                        help="TensorBoard log directory")
    
    # Advanced
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Enable gradient checkpointing")
    parser.add_argument("--no-gradient-checkpointing", action="store_true",
                        help="Disable gradient checkpointing")
    parser.add_argument("--xformers", action="store_true",
                        help="Enable xFormers")
    parser.add_argument("--no-xformers", action="store_true",
                        help="Disable xFormers")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    # Resume
    parser.add_argument("--resume-from-checkpoint", type=str, default=None,
                        help="Resume from checkpoint path")
    
    # Sample generation
    parser.add_argument("--sample-every-n-steps", type=int, default=None,
                        help="Generate samples every N steps")
    parser.add_argument("--sample-prompts", type=str, nargs="+", default=None,
                        help="Prompts for sample generation")
    
    return parser.parse_args()


def load_config(config_path):
    """Load YAML config file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def merge_config_with_args(config, args):
    """Merge config with CLI arguments (CLI takes precedence)"""
    # Model overrides
    if args.base_model:
        config.setdefault('model', {})['base_model'] = args.base_model
    if args.vae:
        config.setdefault('model', {})['vae'] = args.vae
    
    # LoRA overrides
    if args.rank:
        config.setdefault('lora', {})['rank'] = args.rank
    if args.alpha:
        config.setdefault('lora', {})['alpha'] = args.alpha
    
    # Training overrides
    if args.max_train_steps:
        config.setdefault('training', {})['max_train_steps'] = args.max_train_steps
    if args.learning_rate:
        config.setdefault('training', {})['learning_rate'] = args.learning_rate
    if args.batch_size:
        config.setdefault('training', {})['batch_size'] = args.batch_size
    if args.mixed_precision:
        config.setdefault('training', {})['mixed_precision'] = args.mixed_precision
    
    # Gradient checkpointing
    if args.gradient_checkpointing:
        config.setdefault('training', {})['gradient_checkpointing'] = True
    elif args.no_gradient_checkpointing:
        config.setdefault('training', {})['gradient_checkpointing'] = False
    
    # xFormers
    if args.xformers:
        config.setdefault('advanced', {})['xformers'] = True
    elif args.no_xformers:
        config.setdefault('advanced', {})['xformers'] = False
    
    # Output
    config.setdefault('logging', {})['output_dir'] = args.output_dir
    if args.output_name:
        config['logging']['output_name'] = args.output_name
    
    # Logging
    if args.wandb_project:
        config.setdefault('logging', {})['wandb_project'] = args.wandb_project
    if args.wandb_run_name:
        config.setdefault('logging', {})['wandb_run_name'] = args.wandb_run_name
    if args.log_dir:
        config.setdefault('logging', {})['logging_dir'] = args.log_dir
    
    # Data
    config.setdefault('dataset', {})['train_data_dir'] = args.train_data_dir
    if args.val_data_dir:
        config['dataset']['val_data_dir'] = args.val_data_dir
    
    # Resume
    if args.resume_from_checkpoint:
        config['resume_from_checkpoint'] = args.resume_from_checkpoint
    
    # Sampling
    if args.sample_every_n_steps:
        config.setdefault('logging', {})['sample_every_n_steps'] = args.sample_every_n_steps
    if args.sample_prompts:
        config.setdefault('logging', {})['sample_prompts'] = args.sample_prompts
    
    # Seed
    config.setdefault('training', {})['seed'] = args.seed
    
    return config


def main():
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    config = merge_config_with_args(config, args)
    
    # Validate
    if not os.path.exists(args.train_data_dir):
        print(f"Error: Training data directory not found: {args.train_data_dir}")
        sys.exit(1)
    
    if args.val_data_dir and not os.path.exists(args.val_data_dir):
        print(f"Error: Validation data directory not found: {args.val_data_dir}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save merged config
    output_config_path = os.path.join(args.output_dir, "training_config.yaml")
    with open(output_config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Starting LoRA training...")
    print(f"Config: {args.config}")
    print(f"Train data: {args.train_data_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Base model: {config.get('model', {}).get('base_model', 'N/A')}")
    print(f"LoRA rank: {config.get('lora', {}).get('rank', 'N/A')}")
    print(f"Max steps: {config.get('training', {}).get('max_train_steps', 'N/A')}")
    print(f"Learning rate: {config.get('training', {}).get('learning_rate', 'N/A')}")
    print(f"Mixed precision: {config.get('training', {}).get('mixed_precision', 'N/A')}")
    
    # Setup and run training
    try:
        trainer = setup_training(config)
        run_training(trainer, config)
        print("\nTraining completed successfully!")
    except Exception as e:
        print(f"\nTraining failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
