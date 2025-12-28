
"""
SentimentAPI - API de Análisis de Sentimientos en Español
=========================================================

Ejecutar con: uvicorn main:app --reload --port 8000
Documentación: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import joblib
import re
import os
from typing import Optional, Dict, List
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="SentimentAPI",
    description="API de Análisis de Sentimientos en Español",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rutas del modelo
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_model.joblib")
CONFIG_PATH = os.path.join(MODEL_DIR, "model_config.joblib")

vectorizer = None
model = None
model_config = None

stats = {
    "total_requests": 0,
    "positive_count": 0,
    "negative_count": 0,
    "start_time": datetime.now().isoformat()
}

def preprocess_text(text: str) -> str:
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^\w\sáéíóúüñ¡¿]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    stop_words = {'de', 'la', 'que', 'el', 'en', 'y', 'a', 'los', 'del', 'se', 'las',
        'por', 'un', 'para', 'con', 'no', 'una', 'su', 'al', 'es', 'lo', 'como', 
        'más', 'pero', 'sus', 'le', 'ya', 'o', 'fue', 'este', 'ha', 'si', 'porque',
        'esta', 'son', 'entre', 'está', 'cuando', 'muy', 'sin', 'sobre', 'ser'}
    
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    return ' '.join(tokens)

class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    
    @validator('text')
    def text_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('El texto no puede estar vacío')
        return v.strip()

class SentimentResponse(BaseModel):
    prevision: str
    probabilidad: float

def load_model():
    global vectorizer, model, model_config
    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    if os.path.exists(CONFIG_PATH):
        model_config = joblib.load(CONFIG_PATH)
    logger.info("Modelo cargado exitosamente")

@app.on_event("startup")
async def startup_event():
    load_model()

@app.get("/")
async def root():
    return {"nombre": "SentimentAPI", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/stats")
async def get_stats():
    total = stats["total_requests"]
    return {
        "total_requests": total,
        "positive_count": stats["positive_count"],
        "negative_count": stats["negative_count"],
        "positive_percentage": round((stats["positive_count"]/total*100) if total > 0 else 0, 2)
    }

@app.post("/sentiment", response_model=SentimentResponse)
async def analyze_sentiment(input_data: TextInput):
    global stats
    
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado")
    
    processed_text = preprocess_text(input_data.text)
    if not processed_text:
        raise HTTPException(status_code=400, detail="Texto inválido")
    
    text_vectorized = vectorizer.transform([processed_text])
    prediction = model.predict(text_vectorized)[0]
    probabilities = model.predict_proba(text_vectorized)[0]
    class_idx = list(model.classes_).index(prediction)
    probability = probabilities[class_idx]
    
    stats["total_requests"] += 1
    if prediction == "Positive":
        stats["positive_count"] += 1
    else:
        stats["negative_count"] += 1
    
    return SentimentResponse(
        prevision=prediction,
        probabilidad=round(float(probability), 4)
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
