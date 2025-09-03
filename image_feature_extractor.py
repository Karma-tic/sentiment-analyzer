import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import os

def extract_image_features(image_folder):
    """
    Loads a pre-trained CNN and extracts features (embeddings) for each image.
    
    Args:
        image_folder (str): The folder containing the preprocessed images.
    
    Returns:
        pd.DataFrame: A DataFrame with post_id and a list of image features.
    """
    # Load a pre-trained ResNet-50 model
    # We use a model that has been trained on a massive dataset, so it's already smart.
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    
    # Remove the final classification layer, so we get the features, not a classification
    model = torch.nn.Sequential(*list(model.children())[:-1])
    model.eval() # Set the model to evaluation mode

    # Define the preprocessing transformations
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    image_features = []
    
    # Loop through all the images in the folder
    for image_file in os.listdir(image_folder):
        if image_file.endswith('.jpg'):
            try:
                image_path = os.path.join(image_folder, image_file)
                post_id = image_file.split('.')[0]
                
                # Load the image and apply preprocessing
                image = Image.open(image_path).convert('RGB')
                image_tensor = preprocess(image).unsqueeze(0)
                
                # Extract features from the image
                with torch.no_grad():
                    features = model(image_tensor)
                
                # Flatten the features and convert to a list
                features = features.squeeze().numpy().tolist()
                image_features.append({'post_id': post_id, 'image_features': features})
                print(f"Features extracted for image: {image_file}")
                
            except Exception as e:
                print(f"Failed to process image {image_file}: {e}")

    return pd.DataFrame(image_features)

def main():
    """
    Main function to run the image feature extraction pipeline.
    """
    # Specify the folder where images are saved
    images_folder = 'images'
    
    # Extract features from the images
    df_image_features = extract_image_features(images_folder)
    
    if not df_image_features.empty:
        # Save the image features to a CSV file
        df_image_features.to_csv('image_features.csv', index=False)
        print("\nImage features saved to 'image_features.csv'.")
    else:
        print("\nNo images were processed, so no feature file was created.")

if __name__ == "__main__":
    main()