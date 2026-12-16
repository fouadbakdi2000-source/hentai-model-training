#!/usr/bin/env python3
"""
Filter dataset by quality, aesthetics, resolution, and content
"""

import argparse
import os
import sys
import shutil
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from tqdm import tqdm
import numpy as np


def load_aesthetic_predictor(model_path: str = "christophschuhmann/improved-aesthetic-predictor"):
    """Load aesthetic predictor model"""
    from transformers import AutoModel, AutoProcessor
    
    model = AutoModel.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    return model, processor, device


def predict_aesthetic(
    image_path: Path,
    model,
    processor,
    device: str
) -> float:
    """Predict aesthetic score for an image"""
    
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        score = outputs.logits.cpu().numpy()[0][0]
    
    return float(score)


def check_image_quality(
    image_path: Path,
    min_resolution: int = 512,
    max_aspect_ratio: float = 3.0,
    min_file_size_kb: int = 10
) -> Tuple[bool, str]:
    """Check basic image quality criteria"""
    
    # Check file size
    file_size_kb = image_path.stat().st_size / 1024
    if file_size_kb < min_file_size_kb:
        return False, f"File too small: {file_size_kb:.1f}KB"
    
    try:
        with Image.open(image_path) as img:
            img.verify()
        
        with Image.open(image_path) as img:
            width, height = img.size
            
            # Check resolution
            if width < min_resolution or height < min_resolution:
                return False, f"Resolution too low: {width}x{height}"
            
            # Check aspect ratio
            aspect_ratio = max(width, height) / min(width, height)
            if aspect_ratio > max_aspect_ratio:
                return False, f"Aspect ratio too extreme: {aspect_ratio:.2f}"
            
            # Check mode
            if img.mode not in ['RGB', 'RGBA', 'L']:
                return False, f"Unsupported image mode: {img.mode}"
    
    except Exception as e:
        return False, f"Invalid image: {e}"
    
    return True, "OK"


def filter_dataset(
    input_dir: str,
    output_dir: str,
    min_aesthetic: float = 5.5,
    min_resolution: int = 512,
    max_aspect_ratio: float = 3.0,
    min_file_size_kb: int = 10,
    copy_files: bool = True,
    recursive: bool = True,
    aesthetic_model: str = "christophschuhmann/improved-aesthetic-predictor"
):
    """Filter dataset by quality and aesthetics"""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if copy_files:
        output_path.mkdir(parents=True, exist_ok=True)
        images_out = output_path / "images"
        captions_out = output_path / "captions"
        images_out.mkdir(exist_ok=True)
        captions_out.mkdir(exist_ok=True)
    
    # Find image-caption pairs
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    if recursive:
        image_files = [f for f in input_path.rglob("*") if f.suffix.lower() in image_extensions]
    else:
        image_files = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
    
    print(f"Found {len(image_files)} images")
    
    # Load aesthetic predictor
    print("Loading aesthetic predictor...")
    model, processor, device = load_aesthetic_predictor(aesthetic_model)
    print(f"Model loaded on {device}")
    
    # Filter
    passed = 0
    failed_quality = 0
    failed_aesthetic = 0
    failed_missing_caption = 0
    errors = 0
    
    for img_path in tqdm(image_files, desc="Filtering"):
        caption_path = img_path.with_suffix(".txt")
        
        # Check caption exists
        if not caption_path.exists():
            failed_missing_caption += 1
            continue
        
        # Check image quality
        quality_ok, quality_msg = check_image_quality(
            img_path, min_resolution, max_aspect_ratio, min_file_size_kb
        )
        
        if not quality_ok:
            failed_quality += 1
            continue
        
        # Predict aesthetic score
        try:
            aesthetic_score = predict_aesthetic(img_path, model, processor, device)
            
            if aesthetic_score < min_aesthetic:
                failed_aesthetic += 1
                continue
        
        except Exception as e:
            print(f"Error predicting aesthetic for {img_path}: {e}")
            errors += 1
            continue
        
        # Passed all filters
        passed += 1
        
        if copy_files:
            # Copy with hash-based naming to avoid conflicts
            import hashlib
            file_hash = hashlib.md5(str(img_path).encode()).hexdigest()[:16]
            ext = img_path.suffix
            
            shutil.copy2(img_path, images_out / f"{file_hash}{ext}")
            shutil.copy2(caption_path, captions_out / f"{file_hash}.txt")
    
    print(f"\nFiltering complete:")
    print(f"  Passed: {passed}")
    print(f"  Failed quality: {failed_quality}")
    print(f"  Failed aesthetic (<{min_aesthetic}): {failed_aesthetic}")
    print(f"  Missing captions: {failed_missing_caption}")
    print(f"  Errors: {errors}")
    
    return passed


def main():
    parser = argparse.ArgumentParser(description="Filter dataset by quality and aesthetics")
    parser.add_argument("--input", type=str, required=True, help="Input directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--min-aesthetic", type=float, default=5.5, help="Minimum aesthetic score")
    parser.add_argument("--min-resolution", type=int, default=512, help="Minimum resolution")
    parser.add_argument("--max-aspect-ratio", type=float, default=3.0, help="Maximum aspect ratio")
    parser.add_argument("--min-file-size", type=int, default=10, help="Minimum file size in KB")
    parser.add_argument("--move", action="store_true", help="Move instead of copy")
    parser.add_argument("--recursive", action="store_true", help="Search recursively")
    parser.add_argument("--aesthetic-model", type=str, default="christophschuhmann/improved-aesthetic-predictor", help="Aesthetic model")
    
    args = parser.parse_args()
    
    filter_dataset(
        input_dir=args.input,
        output_dir=args.output,
        min_aesthetic=args.min_aesthetic,
        min_resolution=args.min_resolution,
        max_aspect_ratio=args.max_aspect_ratio,
        min_file_size_kb=args.min_file_size,
        copy_files=not args.move,
        recursive=args.recursive,
        aesthetic_model=args.aesthetic_model
    )


if __name__ == "__main__":
    main()
