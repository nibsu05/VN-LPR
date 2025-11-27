import os
import json
import argparse
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

def create_annotated_examples(image_dir, labels_file, output_dir, num_examples=None):
    """
    Create annotated examples of license plates with their labels.
    
    Args:
        image_dir (str): Directory containing license plate images
        labels_file (str): Path to labels JSON file
        output_dir (str): Directory to save annotated examples
        num_examples (int or None): Number of examples to create. If None, create for all.
    """
    # Load labels
    with open(labels_file, 'r', encoding='utf-8') as f:
        labels = json.load(f)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all labeled images
    image_names = list(labels.keys())
    
    # Select images to process
    if num_examples is None:
        sample_names = image_names
    else:
        import random
        sample_names = random.sample(image_names, min(num_examples, len(image_names)))
    
    # Create annotated images
    for img_name in sample_names:
        img_path = os.path.join(image_dir, img_name)
        if not os.path.exists(img_path):
            continue
        
        # Load image
        img = Image.open(img_path)
        draw = ImageDraw.Draw(img)
        
        # Add label text (optional: you can draw text on the image here)
        label = labels[img_name]
        # Example: draw.text((10, 10), label, fill=(255,0,0))
        
        # Save annotated image
        output_path = os.path.join(output_dir, f"annotated_{img_name}")
        img.save(output_path)
        
        print(f"Created annotated example: {output_path} with label '{label}'")

def main():
    parser = argparse.ArgumentParser(description='Create annotated examples of license plates')
    parser.add_argument('--image_dir', type=str, required=True, help='Directory containing license plate images')
    parser.add_argument('--labels_file', type=str, required=True, help='Path to labels JSON file')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save annotated examples')
    parser.add_argument('--num_examples', type=int, default=None, help='Number of examples to create (default: all)')
    
    args = parser.parse_args()
    
    create_annotated_examples(
        args.image_dir,
        args.labels_file,
        args.output_dir,
        args.num_examples
    )

if __name__ == '__main__':
    main() 