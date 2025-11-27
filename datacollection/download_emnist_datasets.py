import os
import numpy as np
import cv2
import requests
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

def get_char_for_label(label):
    """
    Convert EMNIST label to character
    EMNIST balanced dataset has 47 classes (0-9, A-Z, a-z but not all lowercase)
    """
    # EMNIST balanced mapping
    # 0-9 digits: class 0-9
    # A-Z: class 10-35
    # a-z (selected lowercase): class 36-46
    if 0 <= label <= 9:  # 0-9
        return str(label)
    elif 10 <= label <= 35:  # A-Z
        return chr(65 + label - 10)
    elif 36 <= label <= 61:  # a-z
        return chr(97 + label - 36)
    else:
        return 'unknown'

def download_and_process_emnist():
    """
    Download and process EMNIST dataset for OCR training
    """
    print("Downloading and processing EMNIST dataset...")
    
    train_dir = 'data/data_ocr/train'
    test_dir = 'data/data_ocr/test'
    
    # Create output base directories if they don't exist
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Load EMNIST dataset
    (x_train, y_train), (x_test, y_test) = tfds.as_numpy(
        tfds.load(
            'emnist/balanced',
            split=['train', 'test'],
            as_supervised=True,
            batch_size=-1
        )
    )
    
    # Process and save train images to respective folders
    print("Processing and saving training images...")
    process_and_save_images(x_train, y_train, train_dir)
    
    # Process and save test images to respective folders
    print("Processing and saving test images...")
    process_and_save_images(x_test, y_test, test_dir)
    
    print(f"Processed {len(x_train)} train images")
    print(f"Processed {len(x_test)} test images")

def process_and_save_images(images, labels, base_dir):
    """
    Process images and save them to their respective character folders
    """
    # Create character directories
    for i in range(10):  # 0-9
        os.makedirs(os.path.join(base_dir, str(i)), exist_ok=True)
    
    for i in range(26):  # A-Z
        char = chr(65 + i)  # ASCII for 'A' starts at 65
        os.makedirs(os.path.join(base_dir, char), exist_ok=True)
    
    for i in range(26):  # a-z
        char = chr(97 + i)  # ASCII for 'a' starts at 97
        os.makedirs(os.path.join(base_dir, char), exist_ok=True)
    
    # Process each image
    for i, (image, label) in enumerate(zip(images, labels)):
        if i % 1000 == 0:
            print(f"Processing image {i}/{len(images)}")
        
        # Rotate and transpose image for correct orientation
        # EMNIST images are rotated and flipped
        image = np.mean(image, axis=-1)  # Convert to grayscale if needed
        image = np.rot90(np.fliplr(image))  # Correct orientation
        
        # Convert to 8-bit grayscale for saving as image
        image = (image * 255).astype(np.uint8)
        
        # Get character from label
        char = get_char_for_label(label)
        
        # Skip unknown characters
        if char == 'unknown':
            continue
        
        # Create file path
        file_path = os.path.join(base_dir, char, f"{char}_{i}.png")
        
        # Save image
        cv2.imwrite(file_path, image)

def main():
    """
    Main function to download and process EMNIST dataset
    """
    download_and_process_emnist()

if __name__ == "__main__":
    main()