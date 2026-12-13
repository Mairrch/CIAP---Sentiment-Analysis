import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FRONTEND_DIR = BASE_DIR / "frontend"

MODEL_NAME = os.getenv("DISTILBERT_MODEL", "matigg23/ciap-distilbert-sentiment")
MAX_LEN = 128

ID2LABEL = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}

app = FastAPI(title="CIAP - Sentiment Analysis & Opinion Mining (DistilBERT)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()


class ReviewInput(BaseModel):
    text: str


@app.post("/api/predict")
def predict_sentiment(payload: ReviewInput):
    original_text = payload.text.strip()
    if not original_text:
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    start_time = time.perf_counter()

    inputs = tokenizer(
        original_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
    )

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    formatted_probs = {
        ID2LABEL[i]: round(float(prob) * 100, 2)
        for i, prob in enumerate(probs)
    }
    best_idx = int(torch.argmax(logits, dim=-1).item())
    predicted_sentiment = ID2LABEL[best_idx]

    return {
        "original_text": original_text,
        "processed_text": original_text,
        "sentiment": predicted_sentiment,
        "confidence": formatted_probs[predicted_sentiment],
        "probabilities": formatted_probs,
        "latency_ms": latency_ms,
    }


@app.get("/api/dashboard")
def get_dashboard_data():
    bert_metrics = {}
    metrics_path = RESULTS_DIR / "metricas_distilbert-base-uncased.json"
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            bert_metrics = json.load(f)

    error_samples = []
    errors_path = RESULTS_DIR / "muestra_errores_bert.csv"
    if errors_path.exists():
        df_errors = pd.read_csv(errors_path).fillna("")
        error_samples = df_errors.head(8).to_dict(orient="records")

    negative_topics = [
        {
            "id": 1,
            "title": "Service & Support Dissatisfaction",
            "keywords": "service, support, response, wait, issue, help",
        },
        {
            "id": 2,
            "title": "Quality & Usability Complaints",
            "keywords": "bad, broken, poor, experience, problem, disappointing",
        },
        {
            "id": 3,
            "title": "Technical & Reliability Failures",
            "keywords": "error, crash, slow, update, bug, fail",
        },
    ]

    return {
        "bert_metrics": bert_metrics,
        "error_samples": error_samples,
        "negative_topics": negative_topics,
    }


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")