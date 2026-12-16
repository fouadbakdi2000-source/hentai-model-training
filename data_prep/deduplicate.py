#!/usr/bin/env python3
"""
Perceptual deduplication of dataset images using pHash/dHash
"""

import argparse
import os
import sys
import shutil
from pathlib import Path
from typing import List, Tuple, Dict

from PIL import Image
import imagehash
from tqdm import tqdm


def compute_hash(image_path: Path, hash_size: int = 8, hash_type: str = "phash") -> imagehash.ImageHash:
    """Compute perceptual hash of an image"""
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            
            if hash_type == "phash":
                return imagehash.phash(img, hash_size=hash_size)
            elif hash_type == "dhash":
                return imagehash.dhash(img, hash_size=hash_size)
            elif hash_type == "whash":
                return imagehash.whash(img, hash_size=hash_size)
            elif hash_type == "ahash":
                return imagehash.average_hash(img, hash_size=hash_size)
            else:
                raise ValueError(f"Unknown hash type: {hash_type}")
    except Exception as e:
        print(f"Error hashing {image_path}: {e}")
        return None


def find_duplicates(
    input_dir: str,
    hash_size: int = 8,
    hash_type: str = "phash",
    threshold: int = 5,
    recursive: bool = True
) -> Dict[imagehash.ImageHash, List[Path]]:
    """Find duplicate images using perceptual hashing"""
    
    input_path = Path(input_dir)
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    if recursive:
        image_files = [f for f in input_path.rglob("*") if f.suffix.lower() in image_extensions]
    else:
        image_files = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
    
    print(f"Found {len(image_files)} images")
    
    # Compute hashes
    hashes = {}
    hash_to_files = {}
    
    for img_path in tqdm(image_files, desc="Computing hashes"):
        img_hash = compute_hash(img_path, hash_size, hash_type)
        if img_hash is None:
            continue
        
        if img_hash not in hash_to_files:
            hash_to_files[img_hash] = []
        hash_to_files[img_hash].append(img_path)
    
    # Find near-duplicates
    duplicate_groups = {}
    processed = set()
    
    hash_list = list(hash_to_files.keys())
    
    for i, h1 in enumerate(tqdm(hash_list, desc="Finding duplicates")):
        if h1 in processed:
            continue
        
        group = hash_to_files[h1][:]
        processed.add(h1)
        
        for h2 in hash_list[i+1:]:
            if h2 in processed:
                continue
            
            # Compare hashes
            diff = h1 - h2
            if diff <= threshold:
                group.extend(hash_to_files[h2])
                processed.add(h2)
        
        if len(group) > 1:
            duplicate_groups[h1] = group
    
    return duplicate_groups


def deduplicate_dataset(
    input_dir: str,
    output_dir: str,
    hash_size: int = 8,
    hash_type: str = "phash",
    threshold: int = 5,
    keep_highest_quality: bool = True,
    copy_files: bool = True,
    recursive: bool = True
):
    """Remove duplicate images from dataset"""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if copy_files:
        output_path.mkdir(parents=True, exist_ok=True)
        images_out = output_path / "images"
        captions_out = output_path / "captions"
        images_out.mkdir(exist_ok=True)
        captions_out.mkdir(exist_ok=True)
    
    # Find duplicates
    duplicate_groups = find_duplicates(input_dir, hash_size, hash_type, threshold, recursive)
    
    print(f"Found {len(duplicate_groups)} duplicate groups")
    
    # Determine which to keep
    to_keep = []
    to_remove = []
    
    for hash_val, group in duplicate_groups.items():
        if keep_highest_quality:
            # Keep the highest quality (largest file size / resolution)
            best = max(group, key=lambda p: p.stat().st_size)
            to_keep.append(best)
            to_remove.extend([p for p in group if p != best])
        else:
            # Keep first
            to_keep.append(group[0])
            to_remove.extend(group[1:])
    
    # Also keep non-duplicate images
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    if recursive:
        all_images = [f for f in input_path.rglob("*") if f.suffix.lower() in image_extensions]
    else:
        all_images = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
    
    duplicate_files = set()
    for group in duplicate_groups.values():
        duplicate_files.update(group)
    
    for img in all_images:
        if img not in duplicate_files:
            to_keep.append(img)
    
    print(f"Keeping: {len(to_keep)}, Removing: {len(to_remove)}")
    
    # Copy/Move kept files
    kept = 0
    for img_path in tqdm(to_keep, desc="Copying kept images"):
        caption_path = img_path.with_suffix(".txt")
        
        if copy_files:
            shutil.copy2(img_path, images_out / img_path.name)
            if caption_path.exists():
                shutil.copy2(caption_path, captions_out / caption_path.name)
        kept += 1
    
    print(f"\nDeduplication complete: {kept} images kept")
    return kept


def main():
    parser = argparse.ArgumentParser(description="Deduplicate dataset using perceptual hashing")
    parser.add_argument("--input", type=str, required=True, help="Input directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--hash-size", type=int, default=8, help="Hash size")
    parser.add_argument("--hash-type", type=str, default="phash", choices=["phash", "dhash", "whash", "ahash"], help="Hash type")
    parser.add_argument("--threshold", type=int, default=5, help="Hamming distance threshold")
    parser.add_argument("--keep-first", action="store_true", help="Keep first instead of highest quality")
    parser.add_argument("--move", action="store_true", help="Move instead of copy")
    parser.add_argument("--recursive", action="store_true", help="Search recursively")
    
    args = parser.parse_args()
    
    deduplicate_dataset(
        input_dir=args.input,
        output_dir=args.output,
        hash_size=args.hash_size,
        hash_type=args.hash_type,
        threshold=args.threshold,
        keep_highest_quality=not args.keep_first,
        copy_files=not args.move,
        recursive=args.recursive
    )


if __name__ == "__main__":
    main()
