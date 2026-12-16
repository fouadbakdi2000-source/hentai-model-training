#!/usr/bin/env python3
"""
Auto-tag images using WD14 Tagger for anime/hentai datasets
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from tqdm import tqdm


def load_wd14_model(model_path: str = "SmilingWolf/wd-v1-4-convnext-tagger-v2"):
    """Load WD14 tagger model"""
    from transformers import AutoModelForImageClassification, AutoProcessor
    
    model = AutoModelForImageClassification.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    return model, processor, device


def tag_image(
    image_path: Path,
    model,
    processor,
    device: str,
    threshold: float = 0.35,
    character_threshold: float = 0.85,
    general_threshold: float = 0.35
) -> Tuple[List[str], List[str], List[str]]:
    """Tag a single image"""
    
    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]
    
    # Get labels
    id2label = model.config.id2label
    
    general_tags = []
    character_tags = []
    
    for idx, prob in enumerate(probs):
        label = id2label[idx]
        
        if label.startswith("rating:"):
            continue
        elif label.startswith("character:"):
            if prob >= character_threshold:
                character_tags.append(label.replace("character:", ""))
        elif label.startswith("general:"):
            if prob >= general_threshold:
                general_tags.append(label.replace("general:", ""))
        else:
            if prob >= threshold:
                general_tags.append(label)
    
    return general_tags, character_tags, []


def tag_images(
    input_dir: str,
    output_dir: str = None,
    threshold: float = 0.35,
    character_threshold: float = 0.85,
    general_threshold: float = 0.35,
    model_path: str = "SmilingWolf/wd-v1-4-convnext-tagger-v2",
    recursive: bool = True,
    overwrite: bool = False
):
    """Tag all images in directory"""
    
    input_path = Path(input_dir)
    if output_dir:
        output_path = Path(output_dir)
    else:
        output_path = input_path
    
    # Find images
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    if recursive:
        image_files = [f for f in input_path.rglob("*") if f.suffix.lower() in image_extensions]
    else:
        image_files = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
    
    print(f"Found {len(image_files)} images")
    
    # Load model
    print("Loading WD14 model...")
    model, processor, device = load_wd14_model(model_path)
    print(f"Model loaded on {device}")
    
    # Tag images
    tagged = 0
    skipped = 0
    errors = 0
    
    for img_path in tqdm(image_files, desc="Tagging"):
        caption_path = output_path / img_path.relative_to(input_path).with_suffix(".txt")
        
        # Skip if caption exists and not overwrite
        if caption_path.exists() and not overwrite:
            skipped += 1
            continue
        
        try:
            general, character, _ = tag_image(
                img_path, model, processor, device,
                threshold, character_threshold, general_threshold
            )
            
            # Combine tags (character first, then general)
            all_tags = character + general
            caption = ", ".join(all_tags)
            
            # Ensure output directory exists
            caption_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(caption_path, 'w', encoding='utf-8') as f:
                f.write(caption)
            
            tagged += 1
            
        except Exception as e:
            print(f"Error tagging {img_path}: {e}")
            errors += 1
    
    print(f"\nCompleted: {tagged} tagged, {skipped} skipped, {errors} errors")
    return tagged


def main():
    parser = argparse.ArgumentParser(description="Auto-tag images using WD14")
    parser.add_argument("--input", type=str, required=True, help="Input directory with images")
    parser.add_argument("--output", type=str, help="Output directory for captions (default: same as input)")
    parser.add_argument("--threshold", type=float, default=0.35, help="General tag threshold")
    parser.add_argument("--character-threshold", type=float, default=0.85, help="Character tag threshold")
    parser.add_argument("--general-threshold", type=float, default=0.35, help="General tag threshold")
    parser.add_argument("--model", type=str, default="SmilingWolf/wd-v1-4-convnext-tagger-v2", help="WD14 model path")
    parser.add_argument("--recursive", action="store_true", help="Search recursively")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing captions")
    
    args = parser.parse_args()
    
    tag_images(
        input_dir=args.input,
        output_dir=args.output,
        threshold=args.threshold,
        character_threshold=args.character_threshold,
        general_threshold=args.general_threshold,
        model_path=args.model,
        recursive=args.recursive,
        overwrite=args.overwrite
    )


if __name__ == "__main__":
    main()
