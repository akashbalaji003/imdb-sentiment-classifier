# IMDB Sentiment Classifier — Full Project Documentation

A from-scratch, end‑to‑end implementation of a classic text‑classification system on the **IMDB movie reviews** dataset. This project teaches the full lifecycle:

1. **Data processing** (clean text → TF‑IDF vectors)
2. **Model training** (tuned Logistic Regression)
3. **Serving** (FastAPI HTTP API)
4. **Frontend** (simple static HTML/JS client)
5. **Testing & troubleshooting**
6. **How to extend** (SVM/Transformers, pipelines, evaluation)

> This README assumes you created the project using the structure and files in this guide. If you cloned a repo, paths may differ slightly but the flow is identical.

---

## Table of Contents
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Quickstart](#quickstart)
- [Detailed Setup](#detailed-setup)
  - [1) Create & activate the environment](#1-create--activate-the-environment)
  - [2) Place the dataset](#2-place-the-dataset)
  - [3) Preprocess: build TF‑IDF features](#3-preprocess-build-tf-idf-features)
  - [4) Train: tune Logistic Regression](#4-train-tune-logistic-regression)
  - [5) Serve the API](#5-serve-the-api)
  - [6) Start the frontend](#6-start-the-frontend)
  - [7) End‑to‑end test flows](#7-end-to-end-test-flows)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Testing Suggestions](#testing-suggestions)
- [Extending the Project](#extending-the-project)
- [FAQ](#faq)
- [License](#license)

---

## Architecture

```
┌────────────────────┐     ┌───────────────────┐     ┌────────────────────┐     ┌────────────────────┐
│  Raw IMDB dataset  │ ─▶  │  Preprocessing    │ ─▶  │  Model Training     │ ─▶  │  Serving (FastAPI) │
│  data/raw/*.csv    │     │  clean + TF‑IDF   │     │  LogReg + tuning    │     │  /predict endpoint │
└────────────────────┘     └───────────────────┘     └────────────────────┘     └─────────┬──────────┘
                                                                                            │
                                                                                            ▼
                                                                                 ┌────────────────────┐
                                                                                 │ Frontend (Static)  │
                                                                                 │ index.html (fetch) │
                                                                                 └────────────────────┘
```

- **Preprocessing** converts free text to numerical vectors via **TF‑IDF**.
- **Training** uses scikit‑learn’s **LogisticRegression** with `RandomizedSearchCV` for `C` and `penalty`.
- **Serving** loads the saved model and vectorizer once at startup and exposes `POST /predict/`.
- **Frontend** is a minimal HTML/JS page that calls the API and shows the prediction.

---

## Project Structure

```
imdb-sentiment-classifier/
├─ backend/
│  ├─ api.py               # FastAPI app: /predict
│  ├─ data_processing.py   # Clean text + TF‑IDF + split + save artifacts
│  ├─ train_model.py       # RandomizedSearchCV over LogisticRegression
│  └─ requirements.txt     # Python dependencies
├─ frontend/
│  └─ index.html           # Static UI to call the API
├─ data/
│  ├─ raw/IMDB Dataset.csv # Raw CSV (50k reviews) – you provide/download
│  └─ processed/           # Generated: TF‑IDF matrices + labels + vectorizer
└─ model/
   └─ best_sentiment_model.pkl   # Saved trained model
```

> Create empty `data/processed/` and `model/` folders up front; scripts will write into them.

---

## Prerequisites

- **Python** 3.9–3.11 (Windows, macOS, Linux)
- **pip** (comes with Python)
- **Browser** (Chrome/Edge/Firefox/Safari)
- *(Optional for containerized demo)* Docker Desktop

---

## Quickstart

> Two terminals are recommended: one for the API, one for the frontend.

### Windows (PowerShell)

```powershell
# from the project root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt

# preprocess + train (first time)
python backend\data_processing.py
python backend\train_model.py

# API (Terminal A)
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload

# Frontend (Terminal B)
python -m http.server 8501 --directory frontend
# open http://localhost:8501
```

### macOS/Linux

```bash
# from the project root
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt

# preprocess + train (first time)
python backend/data_processing.py
python backend/train_model.py

# API (Terminal A)
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload

# Frontend (Terminal B)
python -m http.server 8501 --directory frontend
# open http://localhost:8501
```

---

## Detailed Setup

### 1) Create & activate the environment

Install packages from `backend/requirements.txt`:

```
fastapi
uvicorn[standard]
pydantic
pandas
numpy
scipy
scikit-learn
joblib
```

> If you intend to visualize or log experiments, you may also install: `matplotlib`, `seaborn`, and a tracker such as `neptune` (optional).

### 2) Place the dataset

Download the IMDB dataset CSV (50k rows) and put it here:

```
data/raw/IMDB Dataset.csv
```

Required columns: `review`, `sentiment` (`positive`/`negative`).

### 3) Preprocess: build TF‑IDF features

Command:
```bash
python backend/data_processing.py
```

What it does:
- Cleans the text (lowercase, strip HTML, URLs, non‑alphanumerics, collapse spaces).
- Splits into train/test (80/20, stratified).
- Builds a **TF‑IDF** vectorizer with `max_features=5000`, `ngram_range=(1,2)`, `sublinear_tf=True`, `min_df=2`.
- Saves:
  - `data/processed/X_train_tfidf.npz`
  - `data/processed/X_test_tfidf.npz`
  - `data/processed/y_train.csv`
  - `data/processed/y_test.csv`
  - `data/processed/tfidf_vectorizer.pkl`

### 4) Train: tune Logistic Regression

Command:
```bash
python backend/train_model.py
```

What it does:
- Loads the TF‑IDF matrices and labels from `data/processed/`
- Runs `RandomizedSearchCV` over:
  - `C ~ loguniform(1e-3, 1e2)`
  - `penalty ∈ {l1, l2}`
- Evaluates on the test split and prints a classification report.
- Saves the best estimator to `model/best_sentiment_model.pkl`.

### 5) Serve the API

Command:
```bash
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload
```

What happens:
- `api.py` loads `data/processed/tfidf_vectorizer.pkl` and `model/best_sentiment_model.pkl`.
- Exposes two routes:
  - `GET /` → health/status
  - `POST /predict/` → returns the sentiment for the posted review
- Open **http://localhost:8000/docs** to try the API interactively.

### 6) Start the frontend

Command:
```bash
python -m http.server 8501 --directory frontend
```

Open **http://localhost:8501**. Type a review, click **Analyze Sentiment**.

### 7) End‑to‑end test flows

**Browser:**
- `http://localhost:8000/docs` → POST `/predict/`
- `http://localhost:8501` → submit a review via the UI

**PowerShell:**
```powershell
$body = @{ review = "I absolutely loved this movie!" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/predict/" -Method POST -Body $body -ContentType "application/json"
```

**macOS/Linux (curl):**
```bash
curl -X POST "http://localhost:8000/predict/" \
  -H "Content-Type: application/json" \
  -d '{"review":"I absolutely loved this movie!"}'
```

---

## API Reference

### `POST /predict/`
- **Request body (JSON):**
  ```json
  { "review": "free text..." }
  ```
- **Response (JSON):**
  ```json
  {
    "sentiment": "positive",
    "confidence": 0.9731
  }
  ```
- **Status codes:**
  - `200` success
  - `422` validation error (malformed JSON / missing `review`)
  - `500` internal error (check server logs for stacktrace)

### `GET /`
- Health/status: `{ "status": "ok" }`

---

## Configuration

- **Model/Vectorizer paths** (in `backend/api.py`):
  ```python
  MODEL_PATH = "model/best_sentiment_model.pkl"
  VECTORIZER_PATH = "data/processed/tfidf_vectorizer.pkl"
  ```
- **CORS**: configured open for local development. Restrict in production.
- **Ports**: API `8000`, frontend `8501`. Change by adding `--port <N>`; if you change the API port, also update `API_URL` in `frontend/index.html`.

---

## Troubleshooting

- **“Could not connect” from client**: API not running or wrong port. Ensure `uvicorn` is up and `API_URL` matches.
- **PowerShell `-H`/`-d` not recognized**: Use `Invoke-RestMethod` or `curl.exe` with JSON quoting.
- **422 Unprocessable Entity**: Request JSON must contain `"review"` string.
- **500 Internal Server Error**: Check Terminal A logs. Common causes:
  - Missing artifacts (`tfidf_vectorizer.pkl`, model `.pkl`) → run preprocessing/training.
  - Path mismatch from moving the project; re‑create the venv: delete `.venv`, then `python -m venv .venv` and reinstall.
- **CORS errors in browser**: Keep frontend at `http://localhost:8501` and API at `http://localhost:8000`, or ensure the origin is allowed in `CORSMiddleware`.
- **Port already in use**: choose another port (`--port 8001`) and update the frontend `API_URL`.

---

## Testing Suggestions

Create `tests/` and add at least:

- **Unit**: `test_text_cleaning.py` (edge cases for `clean_text`)
- **Integration**: `test_api.py` using `fastapi.testclient` to call `/predict/`
- **Smoke**: small set of sample reviews with known label to ensure basic accuracy isn’t regressing.

Example snippet:

```python
# tests/test_api.py
from fastapi.testclient import TestClient
from backend.api import app

client = TestClient(app)

def test_predict_positive():
    r = client.post("/predict/", json={"review": "I loved this movie!"})
    assert r.status_code == 200
    data = r.json()
    assert data["sentiment"] in {"positive", "negative"}
```

---

## Extending the Project

- **Model alternatives**: Linear SVM (`LinearSVC`), Naive Bayes, or Transformers (DistilBERT via `transformers`).
- **Single‑file pipeline**: wrap `clean_text` + TF‑IDF + classifier into a scikit‑learn `Pipeline` and persist once with `joblib.dump(pipeline, ...)`.
- **Hyperparameter search**: switch to `GridSearchCV` or `HalvingRandomSearchCV`; add cross‑val reports.
- **Confidence & calibration**: use `CalibratedClassifierCV` for better probability estimates.
- **Metrics & reports**: store confusion matrix, ROC curves, precision‑recall; write to `reports/` as PNG/CSV.
- **Deployment**: Dockerize FastAPI; add CI/CD; deploy to a small VM or PaaS.
- **Data handling**: add train/dev/test split, k‑fold CV, and input length clipping to speed up inference.

---

## FAQ

**Q: Do I need to train before I can use the API?**  
A: Yes, unless you ship a pre‑trained `model/best_sentiment_model.pkl` and a matching `data/processed/tfidf_vectorizer.pkl` with the project.

**Q: I retrained with different TF‑IDF settings and got worse results.**  
A: Ensure the vectorizer used in serving matches the one used during training; changing `max_features` or n‑grams without retraining the model will break performance (and often runtime).

**Q: PowerShell keeps rejecting my cURL command.**  
A: Use `Invoke-RestMethod` or `curl.exe` (not the alias). See **Quickstart** for working examples.

---

## License

For educational use. If you redistribute datasets, ensure you comply with their original terms.
