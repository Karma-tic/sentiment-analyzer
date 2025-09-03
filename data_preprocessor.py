import pandas as pd
import re

def clean_data(df):
    """
    Cleans and preprocesses the DataFrame for model training.
    """
    print("Starting data cleaning...")
    
    # Fill missing 'text' and 'image_url' values
    df['text'] = df['text'].fillna('')
    df['image_url'] = df['image_url'].fillna('no_image')

    # Now, let's clean the text data
    # Remove URLs
    df['text'] = df['text'].apply(lambda x: re.sub(r'http\S+|@\w+|#', '', x))
    
    # Convert to lowercase
    df['text'] = df['text'].str.lower()
    
    # Remove special characters, but allow numbers and spaces. 
    # This is less aggressive and will keep some content.
    df['text'] = df['text'].apply(lambda x: re.sub(r'[^a-z0-9\s]', '', x))

    # Remove extra whitespace
    df['text'] = df['text'].apply(lambda x: ' '.join(x.split()))
    
    print("Data cleaning complete.")
    return df

def main():
    """
    Main function to run the data collection, cleaning, and saving process.
    """
    csv_file = 'reddit_data.csv'
    
    try:
        df = pd.read_csv(csv_file)
        print("Dataset loaded successfully!\n")
        
        # Display initial info
        print("Initial dataset information:")
        df.info()

        # Clean the data
        cleaned_df = clean_data(df)

        # Save the cleaned DataFrame to a new CSV file
        output_path = 'cleaned_reddit_data.csv'
        cleaned_df.to_csv(output_path, index=False)
        print(f"\nCleaned data saved to {output_path}")

        # Display info about the cleaned data
        print("\nCleaned dataset information:")
        cleaned_df.info()

        print("\nFirst 5 rows of the cleaned data:")
        print(cleaned_df.head())
        
    except FileNotFoundError:
        print(f"Error: The file '{csv_file}' was not found. Make sure the CSV is in the same folder.")

if __name__ == "__main__":
    main()