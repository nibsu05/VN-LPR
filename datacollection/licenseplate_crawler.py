import os
import time
import requests
import argparse
from bs4 import BeautifulSoup
from urllib.parse import urljoin, quote_plus
import random
import json
from tqdm import tqdm
import re
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

class LicensePlateCrawler:
    def __init__(self, output_dir="./data/raw", delay=(1, 3)):
        """
        Initialize the license plate crawler.
        
        Args:
            output_dir (str): Directory to save downloaded images
            delay (tuple): Random delay range between requests (min, max) in seconds
        """
        self.output_dir = output_dir
        self.delay = delay
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Cache-Control": "max-age=0",
        }
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize a session for persistent connections
        self.session = requests.Session()
        
        # Initialize Selenium WebDriver
        chrome_options = Options()
        chrome_options.add_argument("--headless=new")  # Use new headless mode
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-gpu")
        chrome_options.add_argument("--window-size=1920,1080")
        chrome_options.add_argument("--disable-extensions")
        chrome_options.add_argument("--disable-notifications")
        chrome_options.add_argument("--disable-infobars")
        chrome_options.add_argument("--disable-popup-blocking")
        chrome_options.add_argument("--disable-blink-features=AutomationControlled")
        chrome_options.add_argument(f"user-agent={self.headers['User-Agent']}")
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option("useAutomationExtension", False)
        
        try:
            self.driver = webdriver.Chrome(
                service=Service(ChromeDriverManager().install()),
                options=chrome_options
            )
            # Set page load timeout
            self.driver.set_page_load_timeout(30)
            # Set script timeout
            self.driver.set_script_timeout(30)
        except Exception as e:
            print(f"Error initializing Chrome driver: {str(e)}")
            raise
    
    def __del__(self):
        """Clean up resources"""
        if hasattr(self, 'driver'):
            self.driver.quit()
    
    def random_delay(self):
        """Add random delay between requests to avoid being blocked"""
        time.sleep(random.uniform(self.delay[0], self.delay[1]))
    
    def download_image(self, url, filename=None):
        """
        Download an image from the given URL.
        
        Args:
            url (str): URL of the image
            filename (str, optional): Filename to save the image as. If None, will use the last part of the URL.
        
        Returns:
            bool: True if download was successful, False otherwise
        """
        try:
            response = self.session.get(url, headers=self.headers, stream=True, timeout=10)
            if response.status_code != 200:
                return False
            
            # Check if content type is an image
            content_type = response.headers.get('Content-Type', '')
            if not content_type.startswith('image'):
                return False
                
            # Generate filename if not provided
            if filename is None:
                if "Content-Disposition" in response.headers:
                    # Try to extract filename from Content-Disposition header
                    import re
                    matches = re.findall('filename="(.+)"', response.headers["Content-Disposition"])
                    if matches:
                        filename = matches[0]
                    else:
                        # Use last part of URL as filename
                        filename = url.split('/')[-1].split('?')[0]
                else:
                    filename = url.split('/')[-1].split('?')[0]
                
                # Ensure filename is valid
                if not filename or len(filename) < 4 or '.' not in filename:
                    filename = f"license_plate_{int(time.time())}_{random.randint(1000, 9999)}.jpg"
            
            # Save the image
            file_path = os.path.join(self.output_dir, filename)
            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            
            return True
            
        except Exception as e:
            print(f"Error downloading {url}: {str(e)}")
            return False
    
    def crawl_bing_images(self, query, max_images=100):
        """
        Crawl Bing Images for the given query.
        
        Args:
            query (str): Search query
            max_images (int): Maximum number of images to download
        
        Returns:
            int: Number of images successfully downloaded
        """
        print(f"Searching Bing Images for: {query}")
        
        # Format the query for Bing Images
        search_url = f"https://www.bing.com/images/search?q={quote_plus(query)}&first=1"
        
        try:
            # Load the page with Selenium
            self.driver.get(search_url)
            
            # Wait for images to load
            try:
                WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, "img.mimg"))
                )
            except Exception as e:
                print(f"Timeout waiting for images to load: {str(e)}")
                return 0
            
            # Scroll to load more images
            try:
                last_height = self.driver.execute_script("return document.body.scrollHeight")
                scroll_attempts = 0
                max_scroll_attempts = 5
                
                while scroll_attempts < max_scroll_attempts:
                    self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                    time.sleep(2)  # Wait for images to load
                    new_height = self.driver.execute_script("return document.body.scrollHeight")
                    if new_height == last_height:
                        break
                    last_height = new_height
                    scroll_attempts += 1
            except Exception as e:
                print(f"Error while scrolling: {str(e)}")
            
            # Extract image URLs
            image_urls = []
            try:
                # Get all image elements
                image_elements = self.driver.find_elements(By.CSS_SELECTOR, "img.mimg")
                
                for img in image_elements:
                    try:
                        # Get the image URL from src attribute
                        url = img.get_attribute("src")
                        if url and url.startswith("http") and not url.startswith("data:"):
                            image_urls.append(url)
                    except Exception as e:
                        print(f"Error getting image URL: {str(e)}")
                        continue
                
                # If we didn't get enough URLs, try getting full resolution URLs
                if len(image_urls) < max_images:
                    for img in image_elements:
                        try:
                            # Click the image to get the full version
                            img.click()
                            time.sleep(1)  # Wait for the full image to load
                            
                            # Find the full image element
                            full_img = WebDriverWait(self.driver, 5).until(
                                EC.presence_of_element_located((By.CSS_SELECTOR, "img.mainImage"))
                            )
                            
                            # Get the image URL
                            url = full_img.get_attribute("src")
                            if url and url.startswith("http") and not url.startswith("data:"):
                                image_urls.append(url)
                        except Exception as e:
                            print(f"Error processing image: {str(e)}")
                            continue
            except Exception as e:
                print(f"Error extracting image URLs: {str(e)}")
            
            # Remove duplicates while preserving order
            image_urls = list(dict.fromkeys(image_urls))
            
            print(f"Found {len(image_urls)} potential image URLs")
            
            # Download images
            count = 0
            for i, url in enumerate(tqdm(image_urls[:max_images])):
                if self.download_image(url, f"bing_{query.replace(' ', '_')}_{i+1}.jpg"):
                    count += 1
                    print(f"Downloaded {count}/{max_images} images")
                self.random_delay()
                if count >= max_images:
                    break
            
            return count
            
        except Exception as e:
            print(f"Error crawling Bing Images: {str(e)}")
            return 0
    
    def crawl_custom_website(self, url, img_selector="img", max_images=100):
        """
        Crawl a specific website for images using a CSS selector.
        
        Args:
            url (str): URL of the website
            img_selector (str): CSS selector for image elements
            max_images (int): Maximum number of images to download
        
        Returns:
            int: Number of images successfully downloaded
        """
        print(f"Crawling website: {url}")
        
        try:
            # Get the webpage
            response = self.session.get(url, headers=self.headers)
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Find images based on selector
            images = soup.select(img_selector)
            image_urls = []
            
            # Extract image URLs
            for img in images:
                src = img.get('src') or img.get('data-src')
                if not src:
                    continue
                
                # Convert relative URLs to absolute
                if not src.startswith(('http://', 'https://')):
                    src = urljoin(url, src)
                
                image_urls.append(src)
            
            # Download images
            count = 0
            for i, url in enumerate(tqdm(image_urls[:max_images])):
                if self.download_image(url, f"custom_{i+1}.jpg"):
                    count += 1
                    print(f"Downloaded {count}/{max_images} images")
                self.random_delay()
                if count >= max_images:
                    break
            
            return count
            
        except Exception as e:
            print(f"Error crawling website {url}: {str(e)}")
            return 0


def main():
    parser = argparse.ArgumentParser(description='Vietnamese License Plate Image Crawler')
    parser.add_argument('--output', type=str, default='./data/raw', help='Output directory for downloaded images')
    parser.add_argument('--max-images', type=int, default=100, help='Maximum number of images to download per source')
    parser.add_argument('--delay-min', type=float, default=1.0, help='Minimum delay between requests in seconds')
    parser.add_argument('--delay-max', type=float, default=3.0, help='Maximum delay between requests in seconds')
    args = parser.parse_args()
    
    crawler = LicensePlateCrawler(
        output_dir=args.output,
        delay=(args.delay_min, args.delay_max)
    )
    
    # Vietnamese license plate search queries
    queries = [
        "biển số xe Việt Nam",
        "Vietnamese license plate",
        "biển số xe ô tô Việt Nam",
        "biển số xe máy Việt Nam",
        "Vietnam car number plate",
        "Vietnam motorcycle plate"
    ]
    
    # Custom websites known to have license plate images
    # Note: These are examples and may need adjustments
    websites = [
        # Add real websites here - these are just examples
        # {"url": "https://example-car-site.vn/gallery", "selector": "div.car-image img"}
    ]
    
    # Crawl Bing Images for each query
    total_images = 0
    for query in queries:
        count = crawler.crawl_bing_images(query, max_images=args.max_images)
        total_images += count
        print(f"Downloaded {count} images for query: {query}")
    
    # Crawl custom websites
    for website in websites:
        count = crawler.crawl_custom_website(
            url=website["url"],
            img_selector=website.get("selector", "img"),
            max_images=args.max_images
        )
        total_images += count
        print(f"Downloaded {count} images from website: {website['url']}")
    
    print(f"Total images downloaded: {total_images}")


if __name__ == "__main__":
    main() 