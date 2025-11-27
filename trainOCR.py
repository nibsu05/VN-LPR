import os
import joblib
import cv2
import numpy as np
import glob
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Kích thước ảnh kỹ tự
digit_w = 30
digit_h = 60

class SVMModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SVMModel, self).__init__()
        self.linear = nn.Linear(input_size, num_classes)
        
    def forward(self, x):
        return self.linear(x)

def get_digit_data(path):
    digit_list = []
    label_list = []

    # Đọc dữ liệu cho các chữ số từ 0 đến 9
    for number in range(10):
        print(f"Loading data for {number} from {path}{number}")
        images_loaded = False  # Biến để kiểm tra nếu có ảnh được tải
        for img_org_path in glob.iglob(path + str(number) + '/*.jpg'):
            img = cv2.imread(img_org_path, 0)
            if img is not None:
                img = np.array(img)
                img = cv2.resize(img, (digit_w, digit_h))  # Resize ảnh để phù hợp với kích thước
                digit_list.append(img)
                label_list.append(int(number))
                images_loaded = True  # Đánh dấu là đã tải ảnh
        if not images_loaded:
            print(f"Warning: No images found for {number} in {path}{number}")

    # Đọc dữ liệu cho các ký tự A-Z
    for i, char in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
        print(f"Loading data for {char} from {path}{char}")
        images_loaded = False  # Biến để kiểm tra nếu có ảnh được tải
        for img_org_path in glob.iglob(path + char + '/*.jpg'):
            img = cv2.imread(img_org_path, 0)
            if img is not None:
                img = np.array(img)
                img = cv2.resize(img, (digit_w, digit_h))
                digit_list.append(img)
                label_list.append(i + 10)  # Sequential labels: 10-35 for A-Z
                images_loaded = True  # Đánh dấu là đã tải ảnh
        if not images_loaded:
            print(f"Warning: No images found for {char} in {path}{char}")

    return digit_list, label_list

def plot_confusion_matrix(y_true, y_pred, labels):
    """Plot confusion matrix with seaborn"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(15, 15))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45)
    plt.yticks(rotation=45)
    plt.tight_layout()
    plt.savefig('output/confusion_matrix.png')
    plt.close()

def calculate_metrics(y_true, y_pred, labels):
    """Calculate and print all metrics"""
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    # Print metrics
    print("\nModel Performance Metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

    # Save metrics to file
    with open('output/metrics.txt', 'w') as f:
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1-Score: {f1:.4f}\n")

    return accuracy, precision, recall, f1

def main():
    # Check if CUDA is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")

    # Create output directory
    os.makedirs('output', exist_ok=True)

    # Lấy dữ liệu huấn luyện và kiểm tra
    path_train = "D:/vietnam_license_plate-main/data/data_ocr/train/"
    path_test = "D:/vietnam_license_plate-main/data/data_ocr/test/"

    print("Loading training data...")
    digit_train, label_train = get_digit_data(path_train)
    print("Loading test data...")
    digit_test, label_test = get_digit_data(path_test)

    # Kiểm tra nếu không có dữ liệu
    if len(digit_train) == 0 or len(digit_test) == 0:
        print("Error: No images loaded for training or testing. Please check your image directories.")
        return

    # Convert to PyTorch tensors
    print("Converting data to PyTorch tensors...")
    digit_train = torch.FloatTensor(digit_train).reshape(-1, digit_h * digit_w)
    digit_test = torch.FloatTensor(digit_test).reshape(-1, digit_h * digit_w)
    label_train = torch.LongTensor(label_train)
    label_test = torch.LongTensor(label_test)

    # Move data to GPU if available
    digit_train = digit_train.to(device)
    digit_test = digit_test.to(device)
    label_train = label_train.to(device)
    label_test = label_test.to(device)

    # Print data shapes
    print(f"Training data shape: {digit_train.shape}")
    print(f"Test data shape: {digit_test.shape}")
    print(f"Training labels shape: {label_train.shape}")
    print(f"Test labels shape: {label_test.shape}")

    # Create and train model
    print("Training model...")
    num_classes = 36  # 10 digits + 26 letters
    model = SVMModel(digit_h * digit_w, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # Training loop
    num_epochs = 100
    batch_size = 32
    for epoch in range(num_epochs):
        model.train()
        for i in range(0, len(digit_train), batch_size):
            batch_x = digit_train[i:i+batch_size]
            batch_y = label_train[i:i+batch_size]
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

    # Evaluation
    print("Making predictions...")
    model.eval()
    with torch.no_grad():
        outputs = model(digit_test)
        _, y_pred = torch.max(outputs, 1)
        y_pred = y_pred.cpu().numpy()
        label_test = label_test.cpu().numpy()

    # Create labels list for confusion matrix
    labels = [str(i) for i in range(10)] + [chr(i) for i in range(65, 91)]  # 0-9 and A-Z

    # Calculate and plot metrics
    calculate_metrics(label_test, y_pred, labels)
    plot_confusion_matrix(label_test, y_pred, labels)

    # Save model
    xml = "D:/vietnam_license_plate-main/models/best_svm_model.pth"
    if os.path.exists(xml):
        os.remove(xml)
    
    # Create a dictionary to save both model and label mapping
    label_map = {}
    # Add digits 0-9 (labels 0-9)
    for i in range(10):
        label_map[str(i)] = i
    # Add letters A-Z (labels 10-35)
    for i, char in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
        label_map[char] = i + 10
        
    save_dict = {
        'model_state_dict': model.state_dict(),
        'label_map': label_map
    }
    
    torch.save(save_dict, xml)
    print(f"\nModel saved to {xml}")

if __name__ == "__main__":
    main()
