import os
import glob
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns

# ---------------------------------------------------------------
# 1) DATASET
# ---------------------------------------------------------------
class PlateDataset(Dataset):
    def __init__(self, imgs_dir, labels_dir, img_size=448):
        self.img_paths  = sorted(glob.glob(os.path.join(imgs_dir, "*.*")))
        self.labels_dir = labels_dir
        self.img_size   = img_size

    def preprocess(self, img):
        # Gaussian blur + CLAHE
        img = cv2.GaussianBlur(img, (5,5), 0)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l,a,b = cv2.split(lab)
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
        return cv2.cvtColor(cv2.merge((cl,a,b)), cv2.COLOR_LAB2BGR)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img = cv2.imread(img_path)
        img = self.preprocess(img)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        
        # Convert directly to torch tensor to save memory
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        base  = os.path.splitext(os.path.basename(img_path))[0]
        lbl_f = os.path.join(self.labels_dir, base + ".txt")
        
        # More efficient file reading
        with open(lbl_f, 'r') as f:
            tokens = list(map(float, f.read().split()))
        
        # Create tensor directly without numpy intermediary
        box = torch.tensor(tokens[1:5], dtype=torch.float32)
        
        return img, box

# ---------------------------------------------------------------
# 2) CUSTOM YOLO LIGHTNING MODULE with mAP
# ---------------------------------------------------------------
def iou_box(a, b):
    ax1, ay1 = a[0]-a[2]/2, a[1]-a[3]/2
    ax2, ay2 = a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1 = b[0]-b[2]/2, b[1]-b[3]/2
    bx2, by2 = b[0]+b[2]/2, b[1]+b[3]/2
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih   = max(ix2-ix1,0), max(iy2-iy1,0)
    inter    = iw*ih
    union    = a[2]*a[3] + b[2]*b[3] - inter
    return inter/union if union>0 else 0

class YOLO(pl.LightningModule):
    def __init__(self, B=1, C=1, lr=1e-3, lambda_coord=5, lambda_noobj=0.5):
        super().__init__()
        self.B = B
        self.C = C
        self.lr = lr
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.relu = nn.ReLU(inplace=False)
        # encoder
        self.conv1 = nn.Conv2d(3, 32, 4, 2, 1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 4, 2, 1)
        self.bn2   = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128,4, 2, 1)
        self.bn3   = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128,256,4, 2, 1)
        self.bn4   = nn.BatchNorm2d(256)
        self.conv5 = nn.Conv2d(256,512,4, 2, 1)
        self.bn5   = nn.BatchNorm2d(512)
        self.conv6 = nn.Conv2d(512,1024,4, 2, 1)
        self.bn6   = nn.BatchNorm2d(1024)
        # decoder upsamples
        self.conv7 = nn.ConvTranspose2d(1024,256,4, 2, 1)
        self.bn7   = nn.BatchNorm2d(256)
        self.conv8 = nn.ConvTranspose2d(256,64, 4, 2, 1)
        self.bn8   = nn.BatchNorm2d(64)
        # head: outputs B*5 + C channels
        self.conv9 = nn.Conv2d(64, B*5 + C, 3, 1, 1)

        # buffer for validation IoUs
        self._ious = []
        
        # Track metrics across epochs
        self.epoch_train_losses = []
        self.epoch_val_mean_ious = []
        self.epoch_val_map50 = []
        self.epoch_val_map75 = []

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.relu(self.bn5(self.conv5(x)))
        x = self.relu(self.bn6(self.conv6(x)))  # [B,1024,7,7]
        x = self.relu(self.bn7(self.conv7(x)))  # [B,256,14,14]
        x = self.relu(self.bn8(self.conv8(x)))  # [B,64,28,28]
        out = torch.sigmoid(self.conv9(x))      # [B,5B+C,28,28]
        return out.permute(0,2,3,1)             # [B,H,W,5B+C]

    def yolo_loss(self, preds, targets):
        B,H,W,_ = preds.shape
        obj_mask = torch.zeros(B,H,W,device=preds.device)
        tboxes   = torch.zeros(B,H,W,4,device=preds.device)
        for i in range(B):
            x,y,w,h = targets[i]
            cx = min(int(x*W),W-1); cy = min(int(y*H),H-1)
            x_off,y_off = x*W-cx, y*H-cy
            obj_mask[i,cy,cx] = 1
            tboxes[i,cy,cx] = torch.tensor([x_off,y_off,w,h], device=preds.device)
        pred_boxes = preds[...,:4]
        pred_conf  = preds[...,4]
        coord_loss = self.lambda_coord * ((obj_mask.unsqueeze(-1)*(pred_boxes-tboxes)**2).sum())
        obj_loss   = ((obj_mask*(pred_conf-1)**2).sum())
        noobj_loss = self.lambda_noobj * (((1-obj_mask)*pred_conf**2).sum())
        return (coord_loss + obj_loss + noobj_loss) / B

    def training_step(self, batch, batch_idx):
        imgs, boxes = batch
        preds = self(imgs)
        loss = self.yolo_loss(preds, boxes)
        self.log('train_loss', loss, prog_bar=True)
        return loss
        
    def on_train_epoch_end(self):
        # Record the training loss at the end of each epoch
        train_loss = self.trainer.callback_metrics.get('train_loss')
        if train_loss is not None:
            self.epoch_train_losses.append(train_loss.item())

    def on_validation_epoch_start(self) -> None:
        # clear IoUs buffer
        self._ious = []

    def validation_step(self, batch, batch_idx):
        imgs, boxes = batch
        preds = self(imgs)
        B,H,W,_ = preds.shape
        for i in range(B):
            p    = preds[i]
            conf = p[...,4]
            idx  = torch.argmax(conf)
            cy,cx = divmod(idx.item(), W)
            px,py,pw,ph = p[cy,cx,:4]
            x_pred,y_pred = (cx+px)/W, (cy+py)/H
            box_pred = torch.tensor([x_pred,y_pred,pw,ph], device=preds.device)
            iou = iou_box(box_pred, boxes[i].to(preds.device))
            self._ious.append(iou)

    def on_validation_epoch_end(self) -> None:
        all_ious = torch.stack(self._ious)
        map50    = (all_ious >= 0.5).float().mean()
        map75    = (all_ious >= 0.75).float().mean()
        mean_iou = all_ious.mean()

        self.log('val_map50',    map50,    prog_bar=True)
        self.log('val_map75',    map75,    prog_bar=True)
        self.log('val_mean_iou', mean_iou, prog_bar=True)
        
        # Store metrics for plotting
        self.epoch_val_mean_ious.append(mean_iou.item())
        self.epoch_val_map50.append(map50.item())
        self.epoch_val_map75.append(map75.item())

    def get_metrics(self, preds, targets, threshold=0.5):
        """Calculate accuracy, precision, recall, and F1 score"""
        # Print shapes to debug
        print(f"Predictions shape: {preds.shape}")
        print(f"Targets shape: {targets.shape}")
        
        batch_size = preds.shape[0]
        S = 7  # Grid size
        B = self.B  # Number of bounding boxes
        
        try:
            # Extract predictions based on shape
            # If the predictions are already in the expected format, use them directly
            # Otherwise, try to extract the bounding box information
            
            # Check prediction shape and format
            print(f"Raw prediction shape: {preds.shape}")
            
            # For YOLO predictions, extract the box confidence and coordinates
            # Extract bounding box directly without reshaping
            pred_boxes = []
            conf_scores = []
            
            # For each image in the batch
            for i in range(batch_size):
                # Extract the most confident prediction from each image
                # This is a simplified approach that picks the highest confidence box
                if len(preds.shape) == 4:  # [batch, h, w, channels]
                    # Find the highest confidence prediction
                    # Assuming confidence is at index 4, 9, etc. (for each box)
                    confidence_indices = [b*5 + 4 for b in range(B)]
                    all_confidences = preds[i, :, :, confidence_indices]
                    
                    # Get position of highest confidence
                    flat_idx = torch.argmax(all_confidences.view(-1))
                    box_idx = flat_idx % B  # Which box predictor
                    cell_idx = flat_idx // B  # Which cell
                    row_idx = cell_idx // preds.shape[2]
                    col_idx = cell_idx % preds.shape[2]
                    
                    # Get confidence and box coords
                    conf = preds[i, row_idx, col_idx, box_idx*5 + 4]
                    x = preds[i, row_idx, col_idx, box_idx*5 + 0]
                    y = preds[i, row_idx, col_idx, box_idx*5 + 1]
                    w = preds[i, row_idx, col_idx, box_idx*5 + 2]
                    h = preds[i, row_idx, col_idx, box_idx*5 + 3]
                    
                    # Convert to global coordinates
                    x = (col_idx + x) / S
                    y = (row_idx + y) / S
                    
                    conf_scores.append(conf.item())
                    pred_boxes.append(torch.tensor([x, y, w, h]))
                else:
                    # Fallback - use first 5 values as box+conf if shape doesn't match
                    print(f"Using fallback prediction extraction method")
                    if preds[i].numel() >= 5:
                        # Just use the first 4 values as the box coordinates and 5th as confidence
                        box = preds[i].flatten()[:4]
                        conf = preds[i].flatten()[4] if preds[i].numel() > 4 else 0.5  # Default conf
                        conf_scores.append(conf.item())
                        pred_boxes.append(box)
            
            for i in range(batch_size):
                for row in range(S):
                    for col in range(S):
                        # Get confidence scores for each bounding box
                        for b in range(B):
                            conf = preds[i, row, col, b*5 + 4]
                            if conf > threshold:
                                # Extract bounding box coordinates
                                x = preds[i, row, col, b*5 + 0]
                                y = preds[i, row, col, b*5 + 1]
                                w = preds[i, row, col, b*5 + 2]
                                h = preds[i, row, col, b*5 + 3]
                                
                                # Convert to global coordinates
                                x = (col + x) / S
                                y = (row + y) / S
                                
                                conf_scores.append(conf.item())
                                pred_boxes.append(torch.tensor([x, y, w, h]))
            
            # If no predictions above threshold, return zeros
            if len(pred_boxes) == 0:
                print("No predictions above threshold. Returning zeros.")
                return 0, 0, 0, 0
                
            # Stack predictions and targets
            pred_boxes = torch.stack(pred_boxes)
            conf_scores = torch.tensor(conf_scores)
            
            # Convert confidences to binary predictions
            binary_preds = (conf_scores > threshold).float()
            
            # Calculate IoU to determine positives (IoU > 0.5 is a positive)
            ious = []
            for pred_box, target_box in zip(pred_boxes.detach().cpu(), targets.detach().cpu()):
                # Calculate IoU between predicted and ground truth box
                # IoU = area of overlap / area of union
                # Safely unpack the prediction box with error handling
                try:
                    pred_x, pred_y, pred_w, pred_h = pred_box
                    tgt_x, tgt_y, tgt_w, tgt_h = target_box
                    
                    # Convert to corner format for easier calculation
                    pred_x1, pred_y1 = pred_x - pred_w/2, pred_y - pred_h/2
                    pred_x2, pred_y2 = pred_x + pred_w/2, pred_y + pred_h/2
                    
                    tgt_x1, tgt_y1 = tgt_x - tgt_w/2, tgt_y - tgt_h/2
                    tgt_x2, tgt_y2 = tgt_x + tgt_w/2, tgt_y + tgt_h/2
                    
                    # Calculate overlap
                    x_left = max(pred_x1, tgt_x1)
                    y_top = max(pred_y1, tgt_y1)
                    x_right = min(pred_x2, tgt_x2)
                    y_bottom = min(pred_y2, tgt_y2)
                    
                    if x_right < x_left or y_bottom < y_top:
                        ious.append(0.0)  # No overlap
                        continue
                        
                    overlap_area = (x_right - x_left) * (y_bottom - y_top)
                    pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
                    tgt_area = (tgt_x2 - tgt_x1) * (tgt_y2 - tgt_y1)
                    union_area = pred_area + tgt_area - overlap_area
                    
                    iou = overlap_area / union_area if union_area > 0 else 0.0
                    ious.append(iou)
                except ValueError as e:
                    print(f"Error unpacking boxes: {e}")
                    print(f"pred_box shape: {pred_box.shape}, content: {pred_box}")
                    print(f"target_box shape: {target_box.shape}, content: {target_box}")
                    ious.append(0.0)  # Add a default value
            
            # Convert IoUs to binary classification (1 if IoU > 0.5, else 0)
            true_positives = np.array([iou > 0.5 for iou in ious], dtype=np.float32)
            
            # Make sure dimensions match
            print(f"Number of true positives: {len(true_positives)}")
            print(f"Number of binary predictions: {len(binary_preds)}")
            
            # Ensure binary_preds and true_positives have the same length
            min_len = min(len(true_positives), len(binary_preds))
            if min_len == 0:
                return 0, 0, 0, 0
                
            # Truncate to the same length
            true_positives = true_positives[:min_len]
            binary_preds = binary_preds[:min_len].flatten()
            
            # Use sklearn metrics
            accuracy = accuracy_score(true_positives, binary_preds)
            precision = precision_score(true_positives, binary_preds, zero_division=0)
            recall = recall_score(true_positives, binary_preds, zero_division=0)
            f1 = f1_score(true_positives, binary_preds, zero_division=0)
            
            return accuracy, precision, recall, f1
            
        except Exception as e:
            print(f"Error in get_metrics: {e}")
            # Return zeros as fallback
            return 0, 0, 0, 0

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)

# ---------------------------------------------------------------
# 3) TRAIN SCRIPT
# ---------------------------------------------------------------
if __name__ == '__main__':
    # Check CUDA availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        # Set memory growth
        torch.cuda.empty_cache()
    
    # Create output directory for saving model and results
    os.makedirs('models', exist_ok=True)
    os.makedirs('output', exist_ok=True)

    # Initialize datasets
    train_ds = PlateDataset(
        imgs_dir='data/data_detection/images/train',
        labels_dir='data/data_detection/labels/train',
        img_size=448
    )
    val_ds   = PlateDataset(
        imgs_dir='data/data_detection/images/val',
        labels_dir='data/data_detection/labels/val',
        img_size=448
    )
    
    # Create test dataset for final evaluation
    test_ds = PlateDataset(
        imgs_dir='data/data_detection/images/test',
        labels_dir='data/data_detection/labels/test',
        img_size=448
    )

    # Create data loaders with optimized settings for memory efficiency
    train_loader = DataLoader(
        train_ds, 
        batch_size=4,  # Reduced batch size 
        shuffle=True, 
        num_workers=2,  # Reduced number of workers
        persistent_workers=True,
        pin_memory=True
    )
    val_loader   = DataLoader(
        val_ds,   
        batch_size=4,  # Reduced batch size
        shuffle=False, 
        num_workers=2,  # Reduced number of workers
        persistent_workers=True,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=4,  # Reduced batch size
        shuffle=False, 
        num_workers=2,  # Reduced number of workers
        persistent_workers=True,
        pin_memory=True
    )

    # Initialize model and trainer
    model = YOLO()
    
    # Move model to GPU if available
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Lists to track metrics during training
    train_losses = []
    val_losses = []
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    # Number of epochs
    num_epochs = 20
    
    trainer = pl.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        max_epochs=num_epochs,
        enable_progress_bar=True,
        logger=False,  # Disable Tensorboard logging
        precision=16,  # Use mixed precision training for faster training
        callbacks=[pl.callbacks.ModelCheckpoint(monitor='val_mean_iou', mode='max', dirpath='models', filename='best_yolo_plate')]
    )

    # Train the model
    trainer.fit(model, train_loader, val_loader)

    # Save the trained model
    torch.save(model.state_dict(), 'models/best_yolo_plate.pth')
    print("Training completed. Model saved to 'models/best_yolo_plate.pth'")
    
    # Evaluate model on test dataset (or validation if test is empty)
    model.eval()
    # Ensure model is on the correct device
    model = model.to(device)
    all_preds = []
    all_targets = []
    
    # Check if test dataset has samples
    test_samples = len(test_ds)
    eval_loader = test_loader if test_samples > 0 else val_loader
    eval_set_name = "test" if test_samples > 0 else "validation"
    
    print(f"\nEvaluating model on {eval_set_name} dataset ({len(eval_loader.dataset)} samples)...")
    
    with torch.no_grad():
        for batch in eval_loader:
            imgs, targets = batch
            imgs = imgs.to(device)
            targets = targets.to(device)
            preds = model(imgs)
            all_preds.append(preds)
            all_targets.append(targets)
    
    # Only try to concatenate if we have predictions
    if len(all_preds) > 0:
        # Concatenate predictions and targets
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
    
    # Calculate metrics if we have predictions
    if len(all_preds) > 0:
        accuracy, precision, recall, f1 = model.get_metrics(all_preds, all_targets)
    else:
        print("No evaluation data available. Skipping metrics calculation.")
        accuracy, precision, recall, f1 = 0, 0, 0, 0
    
    # Print metrics
    if len(all_preds) > 0:
        print("\nModel Performance Metrics:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
    else:
        print("\nNo metrics to display. Create a test dataset or use validation dataset for evaluation.")
    
    # Save metrics to file
    with open('output/detection_metrics.txt', 'w') as f:
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1 Score: {f1:.4f}\n")
        
        # Add final validation metrics
        if model.epoch_val_mean_ious:
            f.write(f"\nFinal Validation Metrics:\n")
            f.write(f"Mean IoU: {model.epoch_val_mean_ious[-1]:.4f}\n")
            f.write(f"mAP@0.5: {model.epoch_val_map50[-1]:.4f}\n")
            f.write(f"mAP@0.75: {model.epoch_val_map75[-1]:.4f}\n")
    
    # Check if we have any metrics to plot
    if len(model.epoch_val_mean_ious) == 0:
        print("No metrics to plot. Skipping visualization.")
    else:
        # Create epochs array for plotting (starting from 1)
        epochs = np.arange(1, len(model.epoch_val_mean_ious) + 1)
        
        # Create output directory if it doesn't exist
        os.makedirs('output', exist_ok=True)
        
        # Plot metrics
        plt.figure(figsize=(15, 12))
        
        # Plot Mean IoU
        plt.subplot(2, 2, 1)
        plt.plot(epochs, model.epoch_val_mean_ious, marker='o', linestyle='-', color='blue')
        plt.title('Mean IoU Through Training Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Mean IoU')
        plt.grid(True)
        
        # Plot mAP@0.5
        plt.subplot(2, 2, 2)
        plt.plot(epochs, model.epoch_val_map50, marker='o', linestyle='-', color='green')
        plt.title('mAP@0.5 Through Training Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('mAP@0.5')
        plt.grid(True)
        
        # Plot mAP@0.75
        plt.subplot(2, 2, 3)
        plt.plot(epochs, model.epoch_val_map75, marker='o', linestyle='-', color='red')
        plt.title('mAP@0.75 Through Training Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('mAP@0.75')
        plt.grid(True)
        
        # Plot Training Loss
        if len(model.epoch_train_losses) > 0:
            # Check if we have the same number of epochs for losses and metrics
            if len(model.epoch_train_losses) == len(epochs):
                plt.subplot(2, 2, 4)
                plt.plot(epochs, model.epoch_train_losses, marker='o', linestyle='-', color='purple')
                plt.title('Training Loss Through Epochs')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid(True)
            else:
                print(f"Skipping loss plot: mismatched dimensions (losses: {len(model.epoch_train_losses)}, epochs: {len(epochs)})")
        else:
            print("No training losses recorded. Skipping loss plot.")
    
    plt.tight_layout()
    plt.savefig('output/detection_metrics.png')
    plt.close()
    
    # Create confusion matrix for final evaluation if possible
    if len(all_preds) > 0:
        try:
            # Get binary predictions using threshold
            threshold = 0.5
            pred_conf = all_preds[..., 4].cpu().numpy()
            binary_preds = (pred_conf > threshold).astype(int)
            
            # Calculate IoUs and convert to binary classification (1 if IoU > 0.5, else 0)
            ious = []
            for pred_box, target_box in zip(all_preds[..., :4].detach().cpu(), all_targets.detach().cpu()):
                iou = iou_box(pred_box, target_box)
                ious.append(1 if iou > 0.5 else 0)
            
            # Create confusion matrix
            cm = confusion_matrix(ious, binary_preds.flatten())
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
            plt.title('Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig('output/detection_confusion_matrix.png')
            plt.close()
        except Exception as e:
            print(f"Could not create confusion matrix: {e}")
    
    print("Performance metrics and graphs saved to the 'output' directory.")