import os
from flask import Flask, render_template, request
import joblib
import numpy as np
import re

# Get the absolute path to the templates folder
template_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates')

# Initialize the Flask application with the explicit template folder
app = Flask(__name__, template_folder=template_dir)

# --- Load the saved text model and vectorizer ---
try:
    model = joblib.load('sentiment_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
except FileNotFoundError:
    print("Error: Model files not found. Please run model_trainer.py first.")
    model = None
    vectorizer = None

# A helper function to clean a single string of text
def clean_text(text):
    text = str(text)
    text = re.sub(r'http\S+|@\w+|#', '', text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = ' '.join(text.split())
    return text

@app.route('/')
def home():
    """Renders the main page with the sentiment analysis form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the form submission and makes a prediction."""
    if model is None or vectorizer is None:
        return "Error: Models are not loaded. Please check the server logs."

    if request.method == 'POST':
        text_input = request.form.get('text_input', '')

        # --- Preprocess text ---
        cleaned_text = clean_text(text_input)
        
        # Corrected: Handle short inputs by padding
        try:
            text_transformed = vectorizer.transform([cleaned_text]).toarray()
        except ValueError:
            # If the text is too short or empty, create a zero vector
            text_transformed = np.zeros((1, 5000))

        # Make a prediction with the text model
        prediction = model.predict(text_transformed)[0]
        
        return render_template('index.html', prediction=prediction, text_input=text_input)
    
if __name__ == '__main__':
    app.run(debug=True)
