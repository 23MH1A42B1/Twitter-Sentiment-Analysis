import os
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv

import torch
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sentiment-api")

# Configuration
MODEL_PATH = os.getenv("MODEL_PATH", "model_output")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Global model and tokenizer
model = None
tokenizer = None
device = "cpu"

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles startup and shutdown lifespan events.
    Loads the BERT model once during startup.
    """
    global model, tokenizer, device
    logger.info(f"Starting API. Loading model from path: {MODEL_PATH}...")
    
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model directory not found at {MODEL_PATH}. Cannot start API server successfully.")
        # We don't crash startup to allow healthcheck or error handling, but prediction will fail
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
            
            # Use GPU if available
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            model.eval()
            logger.info(f"Model successfully loaded on device: {device}")
        except Exception as e:
            logger.error(f"Failed to load model artifacts: {str(e)}")
            
    yield
    # Clean up on shutdown if needed
    logger.info("Shutting down API server...")

# Initialize FastAPI with lifespan
app = FastAPI(
    title="Twitter Sentiment Analysis API",
    description="REST API for predicting text sentiment using fine-tuned BERT",
    version="1.0.0",
    lifespan=lifespan
)

# Request schema
class PredictionRequest(BaseModel):
    text: str = Field(..., description="The review or tweet text to analyze", min_length=1)

    @field_validator("text")
    @classmethod
    def check_non_empty(cls, v):
        if not v.strip():
            raise ValueError("Text cannot be empty or consist only of whitespace.")
        return v

# Response schema
class PredictionResponse(BaseModel):
    sentiment: str = Field(..., description="Predicted sentiment ('positive' or 'negative')")
    confidence: float = Field(..., description="Model confidence score between 0.0 and 1.0", ge=0.0, le=1.0)

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """
    Health check endpoint to confirm API is running.
    """
    # Simple check to see if model is loaded, we can report status
    model_status = "loaded" if model is not None else "not_loaded"
    return {"status": "ok", "model_status": model_status}

@app.post(
    "/predict", 
    response_model=PredictionResponse, 
    status_code=status.HTTP_200_OK,
    responses={
        400: {"description": "Invalid Input (e.g. empty text)"},
        503: {"description": "Model not loaded yet or failed to load"}
    }
)
async def predict_sentiment(request: PredictionRequest):
    """
    Performs sentiment analysis on a single text string.
    """
    global model, tokenizer, device
    
    if model is None or tokenizer is None:
        logger.error("Prediction requested but model/tokenizer is not loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not available. Check server logs."
        )
        
    try:
        # Preprocess / clean text slightly or just feed directly (model was trained on cleaned text)
        cleaned_text = request.text.strip()
        
        # Tokenize input
        inputs = tokenizer(
            cleaned_text,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        
        # Move inputs to same device as model
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Run inference
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            
        # Extract highest probability index
        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])
        
        # Map to label name (IMDB binary labels: 0 -> negative, 1 -> positive)
        label_map = {0: "negative", 1: "positive"}
        sentiment = label_map.get(pred_idx, "unknown")
        
        logger.info(f"Prediction: '{cleaned_text[:30]}...' -> {sentiment} ({confidence:.4f})")
        
        return PredictionResponse(
            sentiment=sentiment,
            confidence=confidence
        )
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during inference: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=API_PORT, reload=True)
