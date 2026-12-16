#!/usr/bin/env python3
"""
Dataset utilities for anime/hentai training
"""

import os
import random
from pathlib import Path
from typing import List, Tuple, Optional

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class AnimeDataset(Dataset):
    """Dataset for anime/hentai images with captions"""
    
    def __init__(
        self,
        data_dir: str,
        resolution: int = 1024,
        caption_extension: str = ".txt",
        enable_bucket: bool = True,
        min_bucket_reso: int = 256,
        max_bucket_reso: int = 1024,
        base_reso: int = 1024,
        bucket_no_upscale: bool = True,
        bucket_reso_steps: int = 64,
        random_crop: bool = False,
        random_flip: bool = False,
        color_aug: bool = False,
        shuffle_caption: bool = True,
        keep_tokens: int = 1,
        caption_dropout_rate: float = 0.0,
        caption_tag_dropout_rate: float = 0.0,
    ):
        self.data_dir = Path(data_dir)
        self.resolution = resolution
        self.caption_extension = caption_extension
        self.enable_bucket = enable_bucket
        self.min_bucket_reso = min_bucket_reso
        self.max_bucket_reso = max_bucket_reso
        self.base_reso = base_reso
        self.bucket_no_upscale = bucket_no_upscale
        self.bucket_reso_steps = bucket_reso_steps
        self.random_crop = random_crop
        self.random_flip = random_flip
        self.color_aug = color_aug
        self.shuffle_caption = shuffle_caption
        self.keep_tokens = keep_tokens
        self.caption_dropout_rate = caption_dropout_rate
        self.caption_tag_dropout_rate = caption_tag_dropout_rate
        
        # Find image files
        self.image_paths = self._find_images()
        self.buckets = self._create_buckets()
        
        print(f"Found {len(self.image_paths)} images in {data_dir}")
        if self.enable_bucket:
            print(f"Created {len(self.buckets)} aspect ratio buckets")
    
    def _find_images(self) -> List[Path]:
        """Find all image files with corresponding captions"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
        image_paths = []
        
        for ext in image_extensions:
            for img_path in self.data_dir.rglob(f"*{ext}"):
                caption_path = img_path.with_suffix(self.caption_extension)
                if caption_path.exists():
                    image_paths.append(img_path)
                else:
                    # Try alternative caption locations
                    alt_caption = img_path.parent / (img_path.stem + self.caption_extension)
                    if alt_caption.exists():
                        image_paths.append(img_path)
        
        return sorted(image_paths)
    
    def _create_buckets(self) -> dict:
        """Create aspect ratio buckets for efficient training"""
        if not self.enable_bucket:
            return {}
        
        buckets = {}
        
        for img_path in self.image_paths:
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                
                # Calculate aspect ratio
                ar = w / h
                
                # Find closest bucket resolution
                bucket_key = self._get_bucket_key(w, h, ar)
                
                if bucket_key not in buckets:
                    buckets[bucket_key] = []
                buckets[bucket_key].append(img_path)
            except Exception as e:
                print(f"Warning: Could not process {img_path}: {e}")
        
        return buckets
    
    def _get_bucket_key(self, w: int, h: int, ar: float) -> Tuple[int, int]:
        """Get bucket resolution for given dimensions"""
        # Scale to base resolution while maintaining aspect ratio
        if w >= h:
            new_w = self.base_reso
            new_h = int(self.base_reso / ar)
        else:
            new_h = self.base_reso
            new_w = int(self.base_reso * ar)
        
        # Round to bucket steps
        new_w = ((new_w + self.bucket_reso_steps // 2) // self.bucket_reso_steps) * self.bucket_reso_steps
        new_h = ((new_h + self.bucket_reso_steps // 2) // self.bucket_reso_steps) * self.bucket_reso_steps
        
        # Clamp to min/max
        new_w = max(self.min_bucket_reso, min(self.max_bucket_reso, new_w))
        new_h = max(self.min_bucket_reso, min(self.max_bucket_reso, new_h))
        
        # No upscale if enabled
        if self.bucket_no_upscale:
            new_w = min(new_w, w)
            new_h = min(new_h, h)
        
        return (new_w, new_h)
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> dict:
        img_path = self.image_paths[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a blank image
            image = Image.new("RGB", (self.resolution, self.resolution), (0, 0, 0))
        
        # Load caption
        caption_path = img_path.with_suffix(self.caption_extension)
        caption = ""
        if caption_path.exists():
            with open(caption_path, 'r', encoding='utf-8') as f:
                caption = f.read().strip()
        
        # Process caption
        caption = self._process_caption(caption)
        
        # Apply augmentations
        if self.random_flip and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        
        # Resize to bucket resolution if bucketing enabled
        if self.enable_bucket:
            bucket_key = self._get_bucket_key(*image.size, image.size[0] / image.size[1])
            image = image.resize(bucket_key, Image.LANCZOS)
        else:
            image = image.resize((self.resolution, self.resolution), Image.LANCZOS)
        
        # Convert to tensor
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)  # CHW
        image = image * 2.0 - 1.0  # Normalize to [-1, 1]
        
        return {
            "pixel_values": image,
            "caption": caption,
            "image_path": str(img_path)
        }
    
    def _process_caption(self, caption: str) -> str:
        """Process caption with shuffling and dropout"""
        if not caption:
            return ""
        
        # Split by commas (Danbooru style tags)
        tags = [tag.strip() for tag in caption.split(',')]
        
        # Keep first N tokens (usually character/series tags)
        if self.keep_tokens > 0 and len(tags) > self.keep_tokens:
            keep = tags[:self.keep_tokens]
            rest = tags[self.keep_tokens:]
        else:
            keep = []
            rest = tags
        
        # Shuffle rest
        if self.shuffle_caption and rest:
            random.shuffle(rest)
        
        # Caption dropout
        if self.caption_dropout_rate > 0 and random.random() < self.caption_dropout_rate:
            return ""
        
        # Tag dropout
        if self.caption_tag_dropout_rate > 0 and rest:
            rest = [tag for tag in rest if random.random() > self.caption_tag_dropout_rate]
        
        # Combine
        final_tags = keep + rest
        return ", ".join(final_tags)
    
    def collate_fn(self, batch: List[dict]) -> dict:
        """Collate function for DataLoader"""
        pixel_values = torch.stack([item["pixel_values"] for item in batch])
        captions = [item["caption"] for item in batch]
        image_paths = [item["image_path"] for item in batch]
        
        return {
            "pixel_values": pixel_values,
            "captions": captions,
            "image_paths": image_paths
        }


def create_dataloader(
    data_dir: str,
    batch_size: int = 1,
    resolution: int = 1024,
    **kwargs
) -> torch.utils.data.DataLoader:
    """Create DataLoader for training"""
    dataset = AnimeDataset(data_dir, resolution, **kwargs)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=kwargs.get('num_workers', 4),
        persistent_workers=kwargs.get('persistent_workers', True),
        pin_memory=kwargs.get('pin_memory', True),
        collate_fn=dataset.collate_fn
    )
