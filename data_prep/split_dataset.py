#!/usr/bin/env python3
"""
Split dataset into train/val/test sets
"""

import argparse
import os
import sys
import shutil
import random
from pathlib import Path
from typing import List, Tuple


def split_dataset(
    input_dir: str,
    output_dir: str,
    val_split: float = 0.1,
    test_split: float = 0.0,
    seed: int = 42,
    copy_files: bool = True,
    recursive: bool = True
):
    """Split dataset into train/val/test"""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if copy_files:
        for split in ['train', 'val', 'test']:
            (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
            (output_path / split / 'captions').mkdir(parents=True, exist_ok=True)
    
    # Find image-caption pairs
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    if recursive:
        image_files = [f for f in input_path.rglob("*") if f.suffix.lower() in image_extensions]
    else:
        image_files = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
    
    # Filter to only those with captions
    pairs = []
    for img_path in image_files:
        caption_path = img_path.with_suffix(".txt")
        if caption_path.exists():
            pairs.append((img_path, caption_path))
    
    print(f"Found {len(pairs)} image-caption pairs")
    
    # Shuffle
    random.seed(seed)
    random.shuffle(pairs)
    
    # Calculate splits
    total = len(pairs)
    val_count = int(total * val_split)
    test_count = int(total * test_split)
    train_count = total - val_count - test_count
    
    print(f"Train: {train_count}, Val: {val_count}, Test: {test_count}")
    
    # Split
    train_pairs = pairs[:train_count]
    val_pairs = pairs[train_count:train_count + val_count]
    test_pairs = pairs[train_count + val_count:]
    
    # Copy/Move files
    def process_split(pairs: List[Tuple[Path, Path]], split_name: str):
        split_dir = output_path / split_name
        images_dir = split_dir / 'images'
        captions_dir = split_dir / 'captions'
        
        for img_path, cap_path in pairs:
            if copy_files:
                shutil.copy2(img_path, images_dir / img_path.name)
                shutil.copy2(cap_path, captions_dir / cap_path.name)
            else:
                shutil.move(str(img_path), str(images_dir / img_path.name))
                shutil.move(str(cap_path), str(captions_dir / cap_path.name))
    
    process_split(train_pairs, 'train')
    process_split(val_pairs, 'val')
    if test_pairs:
        process_split(test_pairs, 'test')
    
    print(f"\nSplit complete:")
    print(f"  Train: {len(train_pairs)}")
    print(f"  Val: {len(val_pairs)}")
    print(f"  Test: {len(test_pairs)}")
    
    return len(train_pairs), len(val_pairs), len(test_pairs)


def main():
    parser = argparse.ArgumentParser(description="Split dataset into train/val/test")
    parser.add_argument("--input", type=str, required=True, help="Input directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--test-split", type=float, default=0.0, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--move", action="store_true", help="Move instead of copy")
    parser.add_argument("--recursive", action="store_true", help="Search recursively")
    
    args = parser.parse_args()
    
    split_dataset(
        input_dir=args.input,
        output_dir=args.output,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed,
        copy_files=not args.move,
        recursive=args.recursive
    )


if __name__ == "__main__":
    main()
