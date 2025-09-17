import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import re
import string
from typing import Dict, Any
import warnings
warnings.filterwarnings('ignore')

class SpamDetector:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.pipeline = None
        
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def load_data(self, filepath: str) -> tuple:
        """Load and preprocess the spam dataset"""
        print("Loading dataset...")
        
        # Read CSV with proper encoding
        df = pd.read_csv(filepath, encoding='latin-1')
        
        # Use the first two columns (label and message)
        df = df.iloc[:, :2]
        df.columns = ['label', 'message']
        
        # Remove any rows with missing values
        df = df.dropna()
        
        # Preprocess messages
        df['message'] = df['message'].apply(self.preprocess_text)
        
        # Remove empty messages after preprocessing
        df = df[df['message'].str.len() > 0]
        
        print(f"Dataset loaded: {len(df)} messages")
        print(f"Spam messages: {(df['label'] == 'spam').sum()}")
        print(f"Ham messages: {(df['label'] == 'ham').sum()}")
        
        return df['message'].values, df['label'].values
    
    def train_model(self, messages: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Train the spam detection model"""
        print("\nTraining spam detection model...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            messages, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Create pipeline with TF-IDF and Naive Bayes
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=5000,
                stop_words='english',
                lowercase=True,
                ngram_range=(1, 2)
            )),
            ('classifier', MultinomialNB(alpha=0.1))
        ])
        
        # Train the model
        self.pipeline.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.pipeline.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        results = {
            'accuracy': accuracy,
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'test_size': len(X_test),
            'train_size': len(X_train)
        }
        
        return results
    
    def predict(self, message: str) -> Dict[str, Any]:
        """Predict if a message is spam or ham"""
        if self.pipeline is None:
            raise ValueError("Model not trained yet. Call train_model first.")
        
        # Preprocess the message
        processed_message = self.preprocess_text(message)
        
        # Make prediction
        prediction = self.pipeline.predict([processed_message])[0]
        probability = self.pipeline.predict_proba([processed_message])[0]
        
        # Get probabilities for both classes
        classes = self.pipeline.classes_
        prob_dict = dict(zip(classes, probability))
        
        return {
            'message': message,
            'prediction': prediction,
            'confidence': max(probability),
            'probabilities': prob_dict
        }
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        if self.pipeline is None:
            raise ValueError("No model to save. Train the model first.")
        
        joblib.dump(self.pipeline, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a pre-trained model"""
        self.pipeline = joblib.load(filepath)
        print(f"Model loaded from {filepath}")

def main():
    # Initialize detector
    detector = SpamDetector()
    
    # Load and train model
    messages, labels = detector.load_data('spam.csv')
    results = detector.train_model(messages, labels)
    
    # Display results
    print("\n" + "="*50)
    print("SPAM DETECTION MODEL RESULTS")
    print("="*50)
    print(f"Training set size: {results['train_size']}")
    print(f"Test set size: {results['test_size']}")
    print(f"Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print("\nClassification Report:")
    print(results['classification_report'])
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    
    # Save the model
    detector.save_model('spam_model.pkl')
    
    # Test with sample messages
    print("\n" + "="*50)
    print("SAMPLE PREDICTIONS")
    print("="*50)
    
    test_messages = [
        "Free entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121",
        "Hey, how are you doing today?",
        "WINNER!! You have been selected to receive a £900 prize reward!",
        "Can we meet for lunch tomorrow?",
        "Urgent! Click here to claim your free iPhone now!"
    ]
    
    for msg in test_messages:
        result = detector.predict(msg)
        print(f"\nMessage: '{msg[:50]}{'...' if len(msg) > 50 else ''}'")
        print(f"Prediction: {result['prediction'].upper()}")
        print(f"Confidence: {result['confidence']:.4f}")
    
    return detector

if __name__ == "__main__":
    main()
