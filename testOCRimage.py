import os
import imutils
import cv2
import numpy as np
import glob
import torch
import torch.nn as nn
import re
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

# Kích thước ảnh kỹ tự
digit_w = 30
digit_h = 60

class SVMModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SVMModel, self).__init__()
        self.linear = nn.Linear(input_size, num_classes)
        
    def forward(self, x):
        return self.linear(x)

def prepocessing(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    noise_removal = cv2.bilateralFilter(gray_img, 12, 30, 30)
    equal_histogram = cv2.equalizeHist(noise_removal)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morphology_img = cv2.morphologyEx(equal_histogram, cv2.MORPH_OPEN, kernel)
    edged_img = cv2.Canny(morphology_img, 30, 200)
    return edged_img

def findContours(edged_img):
    contours, hierarchy = cv2.findContours(edged_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    listContours = []
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.06 * peri, True)
        if len(approx) == 4:
            listContours.append(approx)
    return listContours

def characterSegment(image, lenCon):
    roi_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    roi_blur = cv2.GaussianBlur(roi_gray, (9, 9), 1)
    ret, thre = cv2.threshold(roi_blur, 100, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((3, 3), np.uint8)
    thre = cv2.dilate(thre, kernel, iterations=1)
    cont, hier = cv2.findContours(thre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cont = sorted(cont, key=cv2.contourArea, reverse=True)[:lenCon]
    return cont, thre

def sort_contours(cnts):
    reverse = False
    i = 0
    boundingBoxes = [cv2.boundingRect(c) for c in cnts]
    (cnts, boundingBoxes) = zip(*sorted(zip(cnts, boundingBoxes), key=lambda b: b[1][i], reverse=reverse))
    return cnts

def get_city_from_plate(plate_number):
    """
    Returns the city/province name based on license plate prefix
    """
    # Dictionary of Vietnamese license plate prefixes and their corresponding cities/provinces
    city_codes = {
        '11': 'Cao Bằng',
        '12': 'Lạng Sơn',
        '14': 'Quảng Ninh',
        '15': 'Hải Phòng',
        '16': 'Hải Phòng',
        '17': 'Thái Bình',
        '18': 'Nam Định',
        '19': 'Phú Thọ',
        '20': 'Thái Nguyên',
        '21': 'Yên Bái',
        '22': 'Tuyên Quang',
        '23': 'Hà Giang',
        '24': 'Lào Cai',
        '25': 'Lai Châu',
        '26': 'Sơn La',
        '27': 'Điện Biên',
        '28': 'Hòa Bình',
        '29': 'Hà Nội',
        '30': 'Hà Nội',
        '31': 'Hà Nội',
        '32': 'Hà Nội',
        '33': 'Hà Nội',
        '34': 'Hải Dương',
        '35': 'Ninh Bình',
        '36': 'Thanh Hóa',
        '37': 'Nghệ An',
        '38': 'Hà Tĩnh',
        '39': 'Đồng Nai',
        '40': 'Hà Nội',
        '41': 'TP. Hồ Chí Minh',
        '43': 'Đà Nẵng',
        '47': 'Đắk Lắk',
        '48': 'Đắk Nông',
        '49': 'Lâm Đồng',
        '50': 'TP. Hồ Chí Minh',
        '51': 'TP. Hồ Chí Minh',
        '52': 'TP. Hồ Chí Minh',
        '53': 'TP. Hồ Chí Minh',
        '54': 'TP. Hồ Chí Minh',
        '55': 'TP. Hồ Chí Minh',
        '56': 'TP. Hồ Chí Minh',
        '57': 'TP. Hồ Chí Minh',
        '58': 'TP. Hồ Chí Minh',
        '59': 'TP. Hồ Chí Minh',
        '60': 'Đồng Nai',
        '61': 'Bình Dương',
        '62': 'Long An',
        '63': 'Tiền Giang',
        '64': 'Vĩnh Long',
        '65': 'Cần Thơ',
        '66': 'Đồng Tháp',
        '67': 'An Giang',
        '68': 'Kiên Giang',
        '69': 'Cà Mau',
        '70': 'Tây Ninh',
        '71': 'Bến Tre',
        '72': 'Bà Rịa - Vũng Tàu',
        '73': 'Quảng Bình',
        '74': 'Quảng Trị',
        '75': 'Thừa Thiên - Huế',
        '76': 'Quảng Ngãi',
        '77': 'Bình Định',
        '78': 'Phú Yên',
        '79': 'Khánh Hòa',
        '80': 'Gia Lai',
        '81': 'Kon Tum',
        '82': 'Bình Thuận',
        '83': 'Ninh Thuận',
        '84': 'Trà Vinh',
        '85': 'Bạc Liêu',
        '86': 'Cần Thơ',
        '87': 'Vĩnh Phúc',
        '88': 'Bắc Giang',
        '89': 'Bắc Kạn',
        '90': 'Bắc Ninh',
        '92': 'Quảng Nam',
        '93': 'Bình Phước',
        '94': 'Sóc Trăng',
        '95': 'Hưng Yên',
        '97': 'Hà Nam',
        '98': 'Hậu Giang',
        '99': 'Cục Đăng kiểm Việt Nam'
    }
    
    # Extract the first 2 digits using regex
    prefix_match = re.search(r'^\d{2}', plate_number)
    if prefix_match:
        prefix = prefix_match.group(0)
        if prefix in city_codes:
            return city_codes[prefix]
    
    return "Unknown"

def detectCharacter(cropped, model, device, label_map, lenCon):
    listContour, thre = characterSegment(cropped, lenCon)
    plate_info = ""
    
    # Create reverse mapping
    reverse_map = {v: k for k, v in label_map.items()}
    
    for cnt in sort_contours(listContour):
        x, y, w, h = cv2.boundingRect(cnt)
        ratio = h / w
        if 1.2 <= ratio <= 4:
            cv2.rectangle(cropped, (x, y), (x + w, y + h), (0, 255, 0), 2)
            child_char = thre[y:y + h, x:x + w]
            child_char = cv2.resize(child_char, dsize=(digit_w, digit_h))
            
            # Convert to PyTorch tensor
            child_char = torch.FloatTensor(child_char).reshape(1, -1).to(device)
            
            # Predict using PyTorch model
            with torch.no_grad():
                outputs = model(child_char)
                _, predicted = torch.max(outputs, 1)
                predicted_idx = predicted.item()
            
            # Get character from label map
            predicted_char = reverse_map[predicted_idx]
            plate_info += str(predicted_char)
            
    return plate_info

def main():
    img_path = "D:/vietnam_license_plate-main/output/plate_1.jpg"
    if not os.path.exists(img_path):
        print(f"File ảnh {img_path} không tồn tại.")
        return

    img = cv2.imread(img_path)
    if img is None:
        print("Không thể mở ảnh. Kiểm tra đường dẫn và định dạng.")
        return

    # Create output directory
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    # Save original image
    cv2.imwrite(os.path.join(output_dir, "1_original.jpg"), img)
    print("Saved original image to output/1_original.jpg")

    listImage = [img]
    for img in listImage:
        # Resize image
        img = imutils.resize(img, width=800)
        cv2.imwrite(os.path.join(output_dir, "2_resized.jpg"), img)
        print("Saved resized image to output/2_resized.jpg")

        # Preprocessing steps
        imgPre = prepocessing(img)
        cv2.imwrite(os.path.join(output_dir, "3_preprocessed.jpg"), imgPre)
        print("Saved preprocessed image to output/3_preprocessed.jpg")

        # Find contours
        list = findContours(imgPre)
        
        # Check if any contours were found
        if not list:
            print("Không tìm thấy biển số xe trong ảnh. Vui lòng thử ảnh khác.")
            return
        
        # Draw contours on original image
        contour_img = img.copy()
        cv2.drawContours(contour_img, list, 0, (0, 255, 0), 4)
        cv2.imwrite(os.path.join(output_dir, "4_contours.jpg"), contour_img)
        print("Saved contour image to output/4_contours.jpg")

        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(list[0])
        rect_img = img.copy()
        cv2.rectangle(rect_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imwrite(os.path.join(output_dir, "5_bounding_rect.jpg"), rect_img)
        print("Saved bounding rectangle image to output/5_bounding_rect.jpg")

        # Crop the plate
        cropped = img[y + 4:y + h - 2, x + 3:x + w + 2]
        cv2.imwrite(os.path.join(output_dir, "6_cropped.jpg"), cropped)
        print("Saved cropped image to output/6_cropped.jpg")

        # Resize cropped image
        cropped = imutils.resize(cropped, width=500)
        cv2.imwrite(os.path.join(output_dir, "7_resized_cropped.jpg"), cropped)
        print("Saved resized cropped image to output/7_resized_cropped.jpg")

        # Load PyTorch model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            # Load the saved dictionary
            checkpoint = torch.load('D:/vietnam_license_plate-main/models/best_svm_model.pth', map_location=device)
            
            # Check if it's the new format (dictionary with model_state_dict and label_map)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # Extract the model state dict and label map
                state_dict = checkpoint['model_state_dict']
                label_map = checkpoint['label_map']
            else:
                # Create label map manually for backward compatibility
                label_map = {}
                # Add digits 0-9 (labels 0-9)
                for i in range(10):
                    label_map[str(i)] = i
                # Add letters A-Z (labels 10-35)
                for i, char in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
                    label_map[char] = i + 10
                # Use the loaded state dict directly
                state_dict = checkpoint
            
            # Initialize model with 36 classes (10 digits + 26 letters)
            model = SVMModel(digit_h * digit_w, 36).to(device)
            model.load_state_dict(state_dict)
            model.eval()
            
            # Create reverse mapping from index to character
            reverse_map = {v: k for k, v in label_map.items()}
        except Exception as e:
            print(f"Không thể tải mô hình: {e}")
            return

        # Process based on ratio
        plate_info = ""
        ratio = w / h
        if 0.8 <= ratio <= 2.8:
            h, w, _ = cropped.shape
            half = h // 2
            top = cropped[:half, :]
            bot = cropped[half:, :]
            
            # Save split images
            cv2.imwrite(os.path.join(output_dir, "8_top_half.jpg"), top)
            cv2.imwrite(os.path.join(output_dir, "9_bottom_half.jpg"), bot)
            print("Saved split images to output/8_top_half.jpg and output/9_bottom_half.jpg")
            
            plate_info += detectCharacter(top, model, device, label_map, 4)
            plate_info += detectCharacter(bot, model, device, label_map, 6)
        else:
            plate_info += detectCharacter(cropped, model, device, label_map, 10)

        # Save final result with text
        result_img = cropped.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        font_thickness = 2
        text_color = (0, 255, 0)  # Green color
        text_position = (10, 30)  # Position at top-left corner
        
        # Add text background for better visibility
        (text_width, text_height), _ = cv2.getTextSize(plate_info, font, font_scale, font_thickness)
        cv2.rectangle(result_img, 
                     (text_position[0] - 5, text_position[1] - text_height - 5),
                     (text_position[0] + text_width + 5, text_position[1] + 5),
                     (0, 0, 0),  # Black background
                     -1)  # Filled rectangle
        
        # Add the license plate text
        cv2.putText(result_img, plate_info, text_position, font, font_scale, text_color, font_thickness)
        
        # Add city/province information below the plate number
        city = get_city_from_plate(plate_info)
        city_position = (text_position[0], text_position[1] + 40)
        city_text = f"From: {city}"
        
        # Add background for city text
        (city_width, city_height), _ = cv2.getTextSize(city_text, font, font_scale, font_thickness)
        cv2.rectangle(result_img,
                     (city_position[0] - 5, city_position[1] - city_height - 5),
                     (city_position[0] + city_width + 5, city_position[1] + 5),
                     (0, 0, 0),  # Black background
                     -1)  # Filled rectangle
        
        # Add the city text
        cv2.putText(result_img, city_text, city_position, font, font_scale, text_color, font_thickness)
        
        # Save the final result
        cv2.imwrite(os.path.join(output_dir, "10_final_result.jpg"), result_img)
        print("Saved final result to output/10_final_result.jpg")

        # Identify city/province from the plate number
        city = get_city_from_plate(plate_info)
        print("Bien so =", plate_info)
        print("City/Province =", city)
        
        # Display results in a GUI window
        display_results(cropped, plate_info, city)

        # Save the cropped license plate
        cv2.imwrite('output/cropped_plate.jpg', cropped)
        
        # Convert to grayscale
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        cv2.imwrite('output/1_gray.jpg', gray)
        
        # Apply bilateral filter to remove noise while keeping edges sharp
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        cv2.imwrite('output/2_bilateral_blur.jpg', blur)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        cv2.imwrite('output/3_adaptive_thresh.jpg', thresh)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw all contours on a copy of the image
        contour_img = cropped.copy()
        cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
        cv2.imwrite('output/4_all_contours.jpg', contour_img)
        
        # Filter contours by area and aspect ratio
        char_contours = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h)
            area = cv2.contourArea(cnt)
            
            # Draw rectangle around each contour
            cv2.rectangle(contour_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
            
            if 0.1 < aspect_ratio < 1.0 and area > 100:
                char_contours.append(cnt)
        
        cv2.imwrite('output/5_filtered_contours.jpg', contour_img)
        
        # Sort contours from left to right
        char_contours = sorted(char_contours, key=lambda c: cv2.boundingRect(c)[0])
        
        # Create a copy of the image for drawing final character boxes
        final_img = cropped.copy()
        
        # Process each character
        for i, cnt in enumerate(char_contours):
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Extract character
            char_img = thresh[y:y+h, x:x+w]
            
            # Resize to 30x60 to match model's expected input size
            char_img = cv2.resize(char_img, (digit_w, digit_h))
            
            # Save individual character images
            cv2.imwrite(f'output/char_{i}.jpg', char_img)
            
            # Draw rectangle around character
            cv2.rectangle(final_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Convert to PyTorch tensor
            char_img = torch.FloatTensor(char_img).reshape(1, -1).to(device)
            
            # Predict using PyTorch model
            with torch.no_grad():
                outputs = model(char_img)
                _, predicted = torch.max(outputs, 1)
                predicted_idx = predicted.item()
            
            # Get the predicted character from label map
            predicted_char = reverse_map[predicted_idx]
            
            # Draw the predicted character
            cv2.putText(final_img, str(predicted_char), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Save the final image with all characters detected and recognized
        cv2.imwrite('output/6_final_result.jpg', final_img)
        
        # Save the original image with the license plate region marked
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imwrite('output/7_original_with_plate.jpg', img)
        
        print("Processing complete. Check the 'output' directory for all intermediate images.")

def display_results(img, plate_number, city):
    """Display license plate recognition results in a GUI window"""
    # Create main window
    root = tk.Tk()
    root.title("Vietnam License Plate Recognition")
    root.geometry("800x600")
    root.configure(bg="#f0f0f0")
    
    # Add a title label
    title_label = tk.Label(root, text="License Plate Recognition Results", 
                          font=("Arial", 20, "bold"), bg="#f0f0f0")
    title_label.pack(pady=20)
    
    # Create a frame for the image and results
    main_frame = ttk.Frame(root)
    main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
    
    # Convert OpenCV image to PIL format
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img)
    
    # Resize the image while maintaining aspect ratio
    img_width = min(500, img.shape[1])
    h_ratio = img_width / img.shape[1]
    img_height = int(img.shape[0] * h_ratio)
    pil_img = pil_img.resize((img_width, img_height), Image.LANCZOS)
    
    # Convert PIL image to Tkinter format
    tk_img = ImageTk.PhotoImage(pil_img)
    
    # Display the image
    img_label = tk.Label(main_frame, image=tk_img)
    img_label.image = tk_img  # Keep a reference to prevent garbage collection
    img_label.pack(pady=10)
    
    # Create a frame for results
    results_frame = ttk.Frame(main_frame)
    results_frame.pack(fill=tk.X, expand=True, pady=20)
    
    # Style for the results
    style = ttk.Style()
    style.configure("Result.TLabel", font=("Arial", 16), padding=10)
    style.configure("Value.TLabel", font=("Arial", 16, "bold"), padding=10, foreground="#0066cc")
    
    # License plate number
    plate_label = ttk.Label(results_frame, text="License Plate Number:", style="Result.TLabel")
    plate_label.grid(row=0, column=0, sticky="w")
    
    plate_value = ttk.Label(results_frame, text=plate_number, style="Value.TLabel")
    plate_value.grid(row=0, column=1, sticky="w")
    
    # City/province information
    city_label = ttk.Label(results_frame, text="Registered in:", style="Result.TLabel")
    city_label.grid(row=1, column=0, sticky="w")
    
    city_value = ttk.Label(results_frame, text=city, style="Value.TLabel")
    city_value.grid(row=1, column=1, sticky="w")
    
    # Add a close button
    close_button = ttk.Button(root, text="Close", command=root.destroy)
    close_button.pack(pady=20)
    
    # Center the window on screen
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry('{}x{}+{}+{}'.format(width, height, x, y))
    
    # Start the main loop
    root.mainloop()

if __name__ == "__main__":
    main()
