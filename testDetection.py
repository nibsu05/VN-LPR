import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import time
from pathlib import Path

# Import the YOLO model class from trainDetection
from trainDetection import YOLO, PlateDataset

def detect_plates(model, img_path, img_size=448, conf_threshold=0.5, device='cuda'):
    # Load and preprocess image
    img0 = cv2.imread(img_path)
    if img0 is None:
        raise ValueError(f"Could not load image at {img_path}")
    
    h0, w0 = img0.shape[:2]
    
    # Preprocess image using the same preprocessing as training
    dataset = PlateDataset(imgs_dir='', labels_dir='', img_size=img_size)
    img = dataset.preprocess(img0)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size)).astype(np.float32) / 255.0
    
    # Convert to tensor and add batch dimension
    x = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        pred = model(x)[0]  # [H,W,5]
    
    # Get predictions above confidence threshold
    H, W, _ = pred.shape
    conf = pred[...,4]
    mask = conf > conf_threshold
    
    # Use vectorized operations for better performance
    cy, cx = torch.where(mask)
    if len(cy) == 0:
        return img0, []
    
    # Get all predictions at once
    px = pred[cy, cx, 0]
    py = pred[cy, cx, 1]
    pw = pred[cy, cx, 2]
    ph = pred[cy, cx, 3]
    conf_values = conf[cy, cx]
    
    # Convert to numpy for faster processing
    cy = cy.cpu().numpy()
    cx = cx.cpu().numpy()
    px = px.cpu().numpy()
    py = py.cpu().numpy()
    pw = pw.cpu().numpy()
    ph = ph.cpu().numpy()
    conf_values = conf_values.cpu().numpy()
    
    # Calculate all boxes at once
    x_ctr = (cx + px) / W
    y_ctr = (cy + py) / H
    
    # Map back to original image coordinates
    bw = (pw * w0).astype(int)
    bh = (ph * h0).astype(int)
    bx = (x_ctr * w0 - bw/2).astype(int)
    by = (y_ctr * h0 - bh/2).astype(int)
    
    # Shift boxes to the right and reduce height
    bx = bx + (bw * 0.2).astype(int)  # Shift right by 20% of width
    bh = (bh * 0.6).astype(int)  # Reduce height by 40%
    by = by + (bh * 0.4).astype(int)  # Move down by 40% of height (increased from 20%)
    
    # Ensure coordinates are within image bounds
    bx = np.clip(bx, 0, w0 - bw)
    by = np.clip(by, 0, h0 - bh)
    
    # Create boxes list
    boxes = list(zip(bx, by, bw, bh, conf_values))
    
    # Apply non-maximum suppression to remove overlapping boxes
    boxes = non_max_suppression(boxes, iou_threshold=0.5)
    
    return img0, boxes

def non_max_suppression(boxes, iou_threshold=0.5):
    """Apply non-maximum suppression to remove overlapping boxes"""
    if not boxes:
        return []
    
    # Convert to numpy array for faster processing
    boxes = np.array(boxes)
    
    # Sort boxes by confidence
    indices = np.argsort(-boxes[:, 4])
    boxes = boxes[indices]
    
    keep = []
    while len(boxes) > 0:
        keep.append(boxes[0])
        if len(boxes) == 1:
            break
            
        # Calculate IoU with remaining boxes
        ious = np.array([calculate_iou(boxes[0], box) for box in boxes[1:]])
        
        # Keep boxes with IoU less than threshold
        boxes = boxes[1:][ious < iou_threshold]
    
    return [tuple(box) for box in keep]

def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two boxes"""
    # Get coordinates
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[0] + box1[2], box2[0] + box2[2])
    y2 = min(box1[1] + box1[3], box2[1] + box2[3])
    
    # Calculate intersection area
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    # Calculate union area
    box1_area = box1[2] * box1[3]
    box2_area = box2[2] * box2[3]
    union = box1_area + box2_area - intersection
    
    # Calculate IoU
    return intersection / union if union > 0 else 0

def visualize_detections(img, boxes, save_path=None):
    """Visualize all detection results"""
    # Create a copy of the image for drawing
    vis_img = img.copy()
    
    # Draw bounding boxes
    for i, (bx, by, bw, bh, conf) in enumerate(boxes):
        # Convert coordinates to integers
        bx, by, bw, bh = map(int, [bx, by, bw, bh])
        
        # Draw rectangle
        cv2.rectangle(vis_img, (bx, by), (bx+bw, by+bh), (0, 255, 0), 2)
        
        # Add confidence score
        conf_text = f"{conf:.2f}"
        cv2.putText(vis_img, conf_text, (bx, by-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Convert to RGB for matplotlib
    vis_img = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)
    
    # Display
    plt.figure(figsize=(10, 6))
    plt.imshow(vis_img)
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        print(f"Saved visualization to {save_path}")
    
    plt.show()

def process_image(model, img_path, output_dir, device='cuda'):
    """Process a single image and return performance metrics"""
    start_time = time.time()
    
    # Detect plates
    img, boxes = detect_plates(model, img_path, device=device)
    
    # Calculate processing time
    process_time = time.time() - start_time
    
    # Save results
    output_path = Path(output_dir) / f"{Path(img_path).stem}_result.jpg"
    visualize_detections(img, boxes, save_path=str(output_path))
    
    # Save cropped plates
    for i, (bx, by, bw, bh, conf) in enumerate(boxes):
        cropped_plate = img[by:by+bh, bx:bx+bw]
        cv2.imwrite(str(Path(output_dir) / f"plate_{Path(img_path).stem}_{i+1}.jpg"), cropped_plate)
    
    return {
        'num_plates': len(boxes),
        'processing_time': process_time,
        'average_confidence': np.mean([box[4] for box in boxes]) if boxes else 0
    }

def main():
    # Create output directory
    output_dir = Path('output')
    output_dir.mkdir(exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load the trained model
    model = YOLO().to(device)
    model.load_state_dict(torch.load('models/best_yolo_plate.pth', map_location=device))
    model.eval()
    
    # Test on images
    test_images = ["images/40.png"]  # Add more images here for batch processing
    
    # Process each image
    total_time = 0
    total_plates = 0
    
    for img_path in test_images:
        print(f"\nProcessing {img_path}...")
        metrics = process_image(model, img_path, output_dir, device)
        
        total_time += metrics['processing_time']
        total_plates += metrics['num_plates']
        
        print(f"Found {metrics['num_plates']} plates")
        print(f"Processing time: {metrics['processing_time']:.3f} seconds")
        print(f"Average confidence: {metrics['average_confidence']:.3f}")
    
    # Print summary
    if len(test_images) > 1:
        print("\nSummary:")
        print(f"Total images processed: {len(test_images)}")
        print(f"Total plates detected: {total_plates}")
        print(f"Average processing time per image: {total_time/len(test_images):.3f} seconds")
        print(f"Average plates per image: {total_plates/len(test_images):.1f}")

if __name__ == "__main__":
    main() 