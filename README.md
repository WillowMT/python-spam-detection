# Spam Detection System

A machine learning-based spam detection system with FastAPI endpoint for real-time predictions.

## Features

- **Machine Learning Model**: Naive Bayes classifier with TF-IDF vectorization
- **High Accuracy**: Achieves >95% accuracy on the SMS spam dataset
- **REST API**: FastAPI-based API for easy integration
- **Real-time Predictions**: Instant spam/ham classification
- **Model Persistence**: Save and load trained models
- **Comprehensive Testing**: Full API test suite included

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python spam_detector.py
```

This will:
- Load and preprocess the spam.csv dataset
- Train the Naive Bayes model
- Display accuracy metrics
- Save the trained model to `spam_model.pkl`

### 3. Start the API Server

```bash
python api.py
# or
uvicorn api:app --reload
```

The API will be available at `http://localhost:8000`

### 4. Test the API

```bash
python test_api.py
```

## API Endpoints

### `GET /`
Root endpoint with API information

### `GET /health`
Health check endpoint

### `POST /predict`
Predict if a message is spam or ham

**Request:**
```json
{
  "message": "Free entry in 2 a wkly comp to win FA Cup final tkts"
}
```

**Response:**
```json
{
  "message": "Free entry in 2 a wkly comp to win FA Cup final tkts",
  "prediction": "spam",
  "confidence": 0.9542,
  "probabilities": {
    "ham": 0.0458,
    "spam": 0.9542
  }
}
```

### `POST /train`
Retrain the model with the dataset

### `GET /model/info`
Get information about the current model

## API Documentation

Once the server is running, visit:
- **Interactive docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Model Performance

The model uses:
- **Algorithm**: Multinomial Naive Bayes
- **Vectorization**: TF-IDF with n-grams (1,2)
- **Features**: Top 5000 features
- **Preprocessing**: Text cleaning, lowercasing, special character removal

Typical performance metrics:
- **Accuracy**: >95%
- **Precision**: >95% for both spam and ham
- **Recall**: >95% for both classes

## File Structure

```
spam-detection/
├── spam.csv              # Dataset
├── spam_detector.py      # Main ML model class
├── api.py               # FastAPI application
├── test_api.py          # API testing script
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── spam_model.pkl      # Trained model (generated)
└── test_results.json   # Test results (generated)
```

## Usage Examples

### Python API

```python
from spam_detector import SpamDetector

# Initialize and train
detector = SpamDetector()
messages, labels = detector.load_data('spam.csv')
results = detector.train_model(messages, labels)

# Make predictions
result = detector.predict("Free iPhone! Click here now!")
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.3f}")
```

### cURL Examples

```bash
# Health check
curl http://localhost:8000/health

# Predict spam
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"message": "Free entry in 2 a wkly comp to win FA Cup final tkts"}'

# Get model info
curl http://localhost:8000/model/info
```

## Development

### Running Tests

```bash
# Start the API server first
python api.py

# In another terminal, run tests
python test_api.py
```

### Model Retraining

The model can be retrained either:
1. By running `python spam_detector.py`
2. By calling the `/train` API endpoint
3. The API automatically trains a model on startup if none exists

## Docker Deployment

### Quick Start with Docker

```bash
# Build and run with docker-compose
docker-compose up --build -d

# Or build and run manually
docker build -t spam-detector .
docker run -p 8000:8000 spam-detector
```

### Docker Commands

```bash
# Build the image
docker build -t spam-detector .

# Run the container
docker run -p 8000:8000 spam-detector

# Run in background
docker run -d -p 8000:8000 --name spam-detector-api spam-detector

# Check container status
docker ps

# View logs
docker logs spam-detector-api

# Stop container
docker stop spam-detector-api

# Remove container
docker rm spam-detector-api
```

### Docker Compose

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs

# Stop services
docker-compose down

# Rebuild and start
docker-compose up --build -d
```

### Docker Testing

```bash
# Test the Docker API
python test_docker.py

# Manual testing
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"message": "FREE! Win a cash prize!"}'
```

### Docker Features

- **Multi-stage build**: Optimized image size
- **Non-root user**: Enhanced security
- **Health checks**: Built-in container health monitoring
- **Auto-training**: Model trains automatically if not found
- **Volume mounting**: Dataset mounted read-only
- **Environment variables**: Configurable settings

## Requirements

- Python 3.7+ (for local development)
- Docker & Docker Compose (for containerized deployment)
- See `requirements.txt` for package dependencies

## Dataset

The system uses the SMS Spam Collection Dataset with:
- 5,574 messages
- Binary classification (spam/ham)
- Preprocessed text data
