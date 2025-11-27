import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
import imutils

# Import the YOLO model class from trainDetection
from trainDetection import YOLO, PlateDataset

def detect_plates(model, img_path, img_size=448, conf_threshold=0.5, device='cuda'):
    """Detect license plates in an image"""
    # Load image
    img0 = cv2.imread(img_path)
    if img0 is None:
        raise ValueError(f"Could not load image at {img_path}")
    
    h0, w0 = img0.shape[:2]
    
    # Preprocess image
    dataset = PlateDataset(imgs_dir='', labels_dir='', img_size=img_size)
    img = dataset.preprocess(img0)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size)).astype(np.float32) / 255.0
    
    # Convert to tensor
    x = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        pred = model(x)[0]  # [H,W,5]
    
    # Get predictions above confidence threshold
    H, W, _ = pred.shape
    conf = pred[...,4]
    mask = conf > conf_threshold
    
    # Get coordinates of predictions
    cy, cx = torch.where(mask)
    if len(cy) == 0:
        return img0, []
    
    # Get all predictions at once
    px = pred[cy, cx, 0]
    py = pred[cy, cx, 1]
    pw = pred[cy, cx, 2]
    ph = pred[cy, cx, 3]
    conf_values = conf[cy, cx]
    
    # Convert to numpy
    cy = cy.cpu().numpy()
    cx = cx.cpu().numpy()
    px = px.cpu().numpy()
    py = py.cpu().numpy()
    pw = pw.cpu().numpy()
    ph = ph.cpu().numpy()
    conf_values = conf_values.cpu().numpy()
    
    # Calculate box coordinates
    x_ctr = (cx + px) / W
    y_ctr = (cy + py) / H
    
    # Map to original image coordinates
    bw = (pw * w0 * 1.2).astype(int)  # Increase width by 20%
    bh = (ph * h0 * 1.2).astype(int)  # Increase height by 20%
    bx = (x_ctr * w0 - bw/2).astype(int)
    by = (y_ctr * h0 - bh/2).astype(int)
    
    # Adjust box positions
    bx = bx + (bw * 0.2).astype(int)  # Shift right by 20% of width
    bh = (bh * 0.6).astype(int)  # Reduce height by 40%
    by = by + (bh * 0.4).astype(int)  # Move down by 40% of height
    
    # Ensure coordinates are within image bounds
    bx = np.clip(bx, 0, w0 - bw)
    by = np.clip(by, 0, h0 - bh)
    
    # Create boxes list
    boxes = list(zip(bx, by, bw, bh, conf_values))
    
    # Apply non-maximum suppression
    boxes = non_max_suppression(boxes, iou_threshold=0.5)
    
    return img0, boxes

def non_max_suppression(boxes, iou_threshold=0.5):
    """Remove overlapping boxes using non-maximum suppression"""
    if not boxes:
        return []
    
    boxes = np.array(boxes)
    indices = np.argsort(-boxes[:, 4])
    boxes = boxes[indices]
    
    keep = []
    while len(boxes) > 0:
        keep.append(boxes[0])
        if len(boxes) == 1:
            break
            
        ious = np.array([calculate_iou(boxes[0], box) for box in boxes[1:]])
        boxes = boxes[1:][ious < iou_threshold]
    
    return [tuple(box) for box in keep]

def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two boxes"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[0] + box1[2], box2[0] + box2[2])
    y2 = min(box1[1] + box1[3], box2[1] + box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = box1[2] * box1[3]
    box2_area = box2[2] * box2[3]
    union = box1_area + box2_area - intersection
    
    return intersection / union if union > 0 else 0

def visualize_detections(img, boxes, save_path=None):
    """Visualize detection results"""
    vis_img = img.copy()
    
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

def main():
    # Create output directory
    output_dir = Path('output')
    output_dir.mkdir(exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load detection model
    detection_model = YOLO().to(device)
    detection_model.load_state_dict(torch.load('models/best_yolo_plate.pth', map_location=device))
    detection_model.eval()
    
    # Test image path
    img_path = "images/2.jpg"
    
    # Detect plates
    print(f"\nProcessing {img_path}...")
    img, boxes = detect_plates(detection_model, img_path, device=device)
    
    if not boxes:
        print("No license plates detected!")
        return
    
    # Display detection results
    print("\nDetected license plates:")
    visualize_detections(img, boxes, save_path=str(output_dir / "detection_result.jpg"))
    
    # Process each detected plate
    for i, (bx, by, bw, bh, conf) in enumerate(boxes):
        # Convert coordinates to integers
        bx, by, bw, bh = map(int, [bx, by, bw, bh])
        
        # Crop plate
        plate_img = img[by:by+bh, bx:bx+bw]
        
        # Save cropped plate
        plate_path = str(output_dir / f"plate_{i+1}.jpg")
        cv2.imwrite(plate_path, plate_img)
        print(f"Saved plate {i+1} to {plate_path}")
        
        # Display cropped plate
        plt.figure(figsize=(8, 4))
        plt.imshow(cv2.cvtColor(plate_img, cv2.COLOR_BGR2RGB))
        plt.title(f"Plate {i+1}")
        plt.axis('off')
        plt.show()
        
        # Call testOCRimage.py on the cropped plate using the full Python path
        print(f"\nRunning OCR on plate {i+1}...")
        python_path = "C:/Users/Asus/AppData/Local/Programs/Python/Python311/python.exe"
        os.system(f'"{python_path}" testOCRimage.py')

if __name__ == "__main__":
    main()