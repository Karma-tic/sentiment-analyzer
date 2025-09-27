import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier # Import RandomForest
from sklearn.metrics import classification_report
import numpy as np
from imblearn.over_sampling import SMOTE 

def clean_text(text):
    """A helper function to clean a single string of text."""
    text = str(text)
    text = re.sub(r'http\S+|@\w+|#', '', text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = ' '.join(text.split())
    return text

def main():
    """
    Main function to run the data processing and model training pipeline.
    """
    raw_data_file = 'reddit_data.csv'
    labeled_data_file = 'labeled_data.csv'

    try:
        raw_df = pd.read_csv(raw_data_file)
        labeled_df = pd.read_csv(labeled_data_file)

        raw_df.set_index('post_id', inplace=True)
        labeled_df.set_index('post_id', inplace=True)

        df = raw_df.join(labeled_df['label'], how='left')
        df = df.dropna(subset=['label'])
        
        print("Data loaded and merged successfully!")
        
        df['title'] = df['title'].apply(clean_text)
        df['text'] = df['text'].apply(clean_text)
        df['combined_text'] = df['title'] + ' ' + df['text']
        
        X = df['combined_text']
        y = df['label']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
        
        vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        X_train_transformed = vectorizer.fit_transform(X_train).toarray()
        X_test_transformed = vectorizer.transform(X_test).toarray()
        
        # We'll use a safer k_neighbors value for SMOTE
        smote = SMOTE(random_state=42, k_neighbors=1)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_transformed, y_train)
        
        print("\nTraining a multiclass Random Forest model...")
        text_model = RandomForestClassifier(n_estimators=100, random_state=42)
        text_model.fit(X_train_resampled, y_train_resampled)
        print("Text model training complete.")
        
        y_pred = text_model.predict(X_test_transformed)
        
        print("\n--- Model Evaluation Report ---")
        print(classification_report(y_test, y_pred, zero_division=0))

        joblib.dump(text_model, 'sentiment_model.pkl')
        joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
        print("\nModel and vectorizer saved successfully.")

    except FileNotFoundError as e:
        print(f"Error: {e}. Make sure 'reddit_data.csv' and 'labeled_data.csv' exist.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
