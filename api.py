from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
import os
from spam_detector import SpamDetector
import uvicorn

# Initialize FastAPI app
app = FastAPI(
    title="Spam Detection API",
    description="API for detecting spam messages using machine learning",
    version="1.0.0"
)

# Initialize the spam detector
detector = SpamDetector()

# Request/Response models
class MessageRequest(BaseModel):
    message: str
    
    class Config:
        schema_extra = {
            "example": {
                "message": "Free entry in 2 a wkly comp to win FA Cup final tkts"
            }
        }

class PredictionResponse(BaseModel):
    message: str
    prediction: str
    confidence: float
    probabilities: Dict[str, float]
    
    class Config:
        schema_extra = {
            "example": {
                "message": "Free entry in 2 a wkly comp to win FA Cup final tkts",
                "prediction": "spam",
                "confidence": 0.95,
                "probabilities": {
                    "ham": 0.05,
                    "spam": 0.95
                }
            }
        }

class TrainingResponse(BaseModel):
    status: str
    accuracy: float
    train_size: int
    test_size: int
    message: str

# Load or train model on startup
@app.on_event("startup")
async def startup_event():
    """Initialize the model on startup"""
    try:
        # Try to load existing model
        if os.path.exists('spam_model.pkl'):
            detector.load_model('spam_model.pkl')
            print("Loaded existing model")
        else:
            # Train new model if no saved model exists
            print("No existing model found. Training new model...")
            if os.path.exists('spam.csv'):
                messages, labels = detector.load_data('spam.csv')
                results = detector.train_model(messages, labels)
                detector.save_model('spam_model.pkl')
                print(f"Model trained with accuracy: {results['accuracy']:.4f}")
            else:
                print("Warning: No spam.csv file found. Model will not be available.")
    except Exception as e:
        print(f"Error during startup: {e}")

# API Endpoints
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Spam Detection API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Predict if a message is spam or ham",
            "POST /train": "Retrain the model with the dataset",
            "GET /health": "Health check endpoint"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    model_status = "loaded" if detector.pipeline is not None else "not_loaded"
    return {
        "status": "healthy",
        "model_status": model_status
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_spam(request: MessageRequest):
    """
    Predict if a message is spam or ham
    
    - **message**: The text message to classify
    
    Returns the prediction, confidence score, and probabilities for both classes.
    """
    try:
        if detector.pipeline is None:
            raise HTTPException(
                status_code=503, 
                detail="Model not loaded. Please train the model first."
            )
        
        if not request.message or request.message.strip() == "":
            raise HTTPException(
                status_code=400,
                detail="Message cannot be empty"
            )
        
        result = detector.predict(request.message)
        
        return PredictionResponse(
            message=result['message'],
            prediction=result['prediction'],
            confidence=result['confidence'],
            probabilities=result['probabilities']
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/train", response_model=TrainingResponse)
async def train_model():
    """
    Retrain the spam detection model
    
    This endpoint retrains the model using the spam.csv dataset.
    """
    try:
        if not os.path.exists('spam.csv'):
            raise HTTPException(
                status_code=404,
                detail="Training dataset (spam.csv) not found"
            )
        
        # Load data and train model
        messages, labels = detector.load_data('spam.csv')
        results = detector.train_model(messages, labels)
        
        # Save the new model
        detector.save_model('spam_model.pkl')
        
        return TrainingResponse(
            status="success",
            accuracy=results['accuracy'],
            train_size=results['train_size'],
            test_size=results['test_size'],
            message=f"Model retrained successfully with {results['accuracy']:.4f} accuracy"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training error: {str(e)}")

@app.get("/model/info")
async def model_info():
    """Get information about the current model"""
    if detector.pipeline is None:
        return {"status": "no_model", "message": "No model loaded"}
    
    # Get some basic model info
    try:
        vectorizer = detector.pipeline.named_steps['tfidf']
        classifier = detector.pipeline.named_steps['classifier']
        
        return {
            "status": "loaded",
            "model_type": "Naive Bayes with TF-IDF",
            "features": vectorizer.max_features,
            "classes": list(classifier.classes_),
            "message": "Model is loaded and ready for predictions"
        }
    except Exception as e:
        return {"status": "error", "message": f"Error getting model info: {str(e)}"}

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
