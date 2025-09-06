# backend/api.py
from pathlib import Path
import re
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Paths
MODEL_PATH = Path("model/best_sentiment_model.pkl")
VECTORIZER_PATH = Path("data/processed/tfidf_vectorizer.pkl")

app = FastAPI(title="IMDB Sentiment API")

# Allow your browser UI to call the API locally
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local dev; restrict in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z0-9'?!.,;:\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# Load artifacts at startup
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train it first.")
if not VECTORIZER_PATH.exists():
    raise FileNotFoundError(f"Vectorizer not found at {VECTORIZER_PATH}. Run data_processing first.")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

class ReviewInput(BaseModel):
    review: str

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/predict/")
def predict(inp: ReviewInput):
    txt = clean_text(inp.review)
    X = vectorizer.transform([txt])
    pred = model.predict(X)[0]
    # Optional: confidence if available
    conf = None
    if hasattr(model, "predict_proba"):
        conf = float(model.predict_proba(X)[0].max())
    return {"sentiment": pred, "confidence": conf}
# backend/api.py