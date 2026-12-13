import json
import re
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="CIAP - Sentiment Analysis & Opinion Mining")

vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
model = joblib.load(MODELS_DIR / "logreg_baseline.joblib")

LABEL_MAP = {
    "0": "Negative",
    "-1": "Negative",
    "1": "Neutral",
    "2": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "positive": "Positive",
}


class ReviewInput(BaseModel):
    text: str


def format_label(raw_label) -> str:
    key = str(raw_label).strip().lower()
    return LABEL_MAP.get(key, str(raw_label).capitalize())


def clean_english_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.post("/api/predict")
def predict_sentiment(payload: ReviewInput):
    original_text = payload.text.strip()
    if not original_text:
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    start_time = time.perf_counter()

    cleaned_text = clean_english_text(original_text)
    X_vec = vectorizer.transform([cleaned_text])
    raw_pred = model.predict(X_vec)[0]
    probabilities = model.predict_proba(X_vec)[0]

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    formatted_probs = {
        format_label(cls): round(float(prob) * 100, 2)
        for cls, prob in zip(model.classes_, probabilities)
    }
    predicted_sentiment = format_label(raw_pred)

    return {
        "original_text": original_text,
        "processed_text": cleaned_text,
        "sentiment": predicted_sentiment,
        "confidence": max(formatted_probs.values()),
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

    # Replace with the exact clusters from notebooks/05_topicos_negativos.ipynb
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
