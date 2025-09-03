import pandas as pd
import requests
from PIL import Image
from io import BytesIO
import os
import time

def download_and_resize_images(df, output_folder='images', target_size=(224, 224)):
    """
    Downloads images from a DataFrame of URLs, resizes them, and saves them.
    
    Args:
        df (pd.DataFrame): DataFrame with an 'image_url' column.
        output_folder (str): The folder to save the images in.
        target_size (tuple): The target size for the images (width, height).
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for index, row in df.iterrows():
        image_url = row['image_url']
        post_id = row['post_id']
        
        # Skip posts with no image
        if pd.isna(image_url) or image_url == 'no_image':
            continue

        try:
            print(f"Downloading image for post ID: {post_id}")
            # Add a short delay to avoid rate-limiting
            time.sleep(0.5)

            # Download the image content with a timeout
            response = requests.get(image_url, timeout=10)
            response.raise_for_status() # Raise an exception for bad status codes

            # Open the image using Pillow and convert to RGB to handle transparency
            image = Image.open(BytesIO(response.content)).convert('RGB')
            image = image.resize(target_size, Image.Resampling.LANCZOS)

            # Save the resized image with a unique filename
            image.save(os.path.join(output_folder, f'{post_id}.jpg'))
            
        except requests.exceptions.RequestException as e:
            print(f"Failed to download image from {image_url}: {e}")
        except Exception as e:
            print(f"An error occurred while processing image for post ID {post_id}: {e}")

def main():
    """
    Main function to load data and run the image preprocessing pipeline.
    """
    # Load the raw data to get the image URLs
    try:
        df = pd.read_csv('reddit_data.csv')
        print("Raw data loaded successfully for image processing.")
        
        # Download and preprocess the images
        download_and_resize_images(df)
        print("\nImage preprocessing complete. Images are saved in the 'images' folder.")

    except FileNotFoundError:
        print("Error: 'reddit_data.csv' not found. Make sure the file exists.")

if __name__ == "__main__":
    main()
