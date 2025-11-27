import os
import requests
import zipfile
from tqdm import tqdm

def download_file(url, filename):
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()  # Raise an exception for bad status codes
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024  # 1 Kibibyte

        with open(filename, 'wb') as file, tqdm(
            desc=filename,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(block_size):
                size = file.write(data)
                bar.update(size)
        return True
    except Exception as e:
        print(f"Error downloading file: {e}")
        return False

# Create data directory if it doesn't exist
data_dir = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(data_dir, exist_ok=True)

# URL for the dataset (using a direct download link)
dataset_url = "https://www.kaggle.com/api/v1/datasets/download/duydieunguyen/licenseplates"
zip_path = os.path.join(data_dir, "licenseplates.zip")

print("Downloading dataset...")
if download_file(dataset_url, zip_path):
    try:
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        # Remove the zip file after extraction
        os.remove(zip_path)
        print(f"Dataset downloaded and extracted to: {data_dir}")
    except zipfile.BadZipFile:
        print("Error: Downloaded file is not a valid zip file. Please check your internet connection and try again.")
    except Exception as e:
        print(f"Error extracting zip file: {e}")
else:
    print("Failed to download the dataset. Please check your internet connection and try again.") 