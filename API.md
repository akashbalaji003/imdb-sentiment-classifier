# API.md — IMDB Sentiment Classifier API

## Base URL
Local development:
```
http://localhost:8000
```

## Endpoints

### `GET /`
Health/status.
```json
{ "status": "ok" }
```

### `POST /predict/`
- **Description:** Predict sentiment of a single review.
- **Request Body (application/json):**
```json
{ "review": "I absolutely loved this movie!" }
```
- **Response (200):**
```json
{
  "sentiment": "positive",
  "confidence": 0.9731
}
```
- **Errors:**
  - `422` — invalid JSON or missing `review`
  - `500` — server error (check logs)

### Example calls

**PowerShell**
```powershell
$body = @{ review = "I absolutely loved this movie!" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/predict/" -Method POST -Body $body -ContentType "application/json"
```

**curl (macOS/Linux)**
```bash
curl -X POST "http://localhost:8000/predict/" \
  -H "Content-Type: application/json" \
  -d '{"review":"I absolutely loved this movie!"}'
```
