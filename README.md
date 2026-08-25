# FraudWithLive — Real-Time Pseudo-Streaming Credit Card Fraud Detection

## Project objective

This project implements the requested architecture:

1. Train a fraud model on past transaction data.
2. Hold out the final chronological portion of the dataset as test/stream data.
3. Stream those transactions one at a time using a Python generator.
4. Score each transaction online using XGBoost + Isolation Forest + threshold tuning + behavioral/rule checks.
5. Return a 0–100 risk score and APPROVE / REVIEW / BLOCK decision.
6. Display the stream in Streamlit through a stable FastAPI Server-Sent Events endpoint.
7. Show high-risk transactions, risk score, fraud-location proxy map and latency.

## Data

The default dataset is the public ULB/Kaggle Credit Card Fraud Detection dataset. It is anonymized and contains `Time`, `V1`–`V28`, `Amount`, and `Class`.

The dataset does **not** contain real card IDs, cities, merchants, devices or geographic locations. Therefore the dashboard uses deterministic demonstration proxy metadata for those fields. The actual ML training and streamed transaction features remain the historical dataset values.

## Folder structure

```text
FraudWithLive_Project/
├── backend/
│   ├── __init__.py
│   ├── database.py
│   ├── features.py
│   ├── generator.py
│   ├── main.py
│   ├── ml_engine.py
│   ├── models.py
│   └── scoring.py
├── frontend/
│   └── streamlit_app.py
├── data/
│   └── creditcard.csv        # downloaded automatically if missing
├── models/
│   └── fraud_model.joblib    # created after first training
├── scripts/
│   └── download_dataset.py
├── requirements.txt
└── README.md
```

## Windows setup

Open PowerShell in the project folder.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the dataset before starting the backend:

```powershell
python scripts\download_dataset.py
```

### Terminal 1 — FastAPI

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Wait until the backend finishes model training/loading.

### Terminal 2 — Streamlit

```powershell
streamlit run frontend\streamlit_app.py --server.port 8501
```

Open:

`http://localhost:8501`

The Streamlit sidebar should show:

`FastAPI URL = http://127.0.0.1:8000`

## What was fixed

### 1. Stable streaming

The FastAPI `/stream` endpoint uses SSE keep-alive messages, checks client disconnects and maintains a replay buffer. This prevents the dashboard from missing the first transactions when it connects slightly after FastAPI starts.

### 2. Blocked transactions

The risk engine uses the validation-tuned XGBoost threshold, Isolation Forest anomaly score and rule score. High-confidence model fraud, severe rule combinations and duplicate-credit patterns are promoted to the `BLOCK` range.

- 0–30 → APPROVE
- 31–70 → REVIEW
- 71–100 → BLOCK

### 3. Credit-card fraud locations

The analytics page shows a map and table for `BLOCK`/`REVIEW` transactions. Locations are explicitly labeled as demonstration proxies because the source dataset is anonymized.

### 4. Duplicate Streamlit widgets

Every repeated `text_input`, `number_input`, `selectbox` and button has a unique `key`, preventing `StreamlitDuplicateElementId`.

### 5. Online latency

The live scoring path does not execute SHAP for every transaction. It uses lightweight trained-model feature importance for online explanations, records `latency_ms` for every decision, and the dashboard displays average decision time. The target is `<50 ms` per online decision on the machine running the project.

### 6. Class imbalance

XGBoost uses `scale_pos_weight`, and the fraud threshold is tuned on the chronological validation set using the precision-recall curve and F1 score.

### 7. Anomaly detection

Isolation Forest is trained only on legitimate training transactions and contributes an anomaly score to the hybrid risk engine.

## API endpoints

- `GET /health`
- `GET /stream`
- `GET /api/v1/model-info`
- `GET /api/v1/transactions`
- `GET /api/v1/transactions/{id}`
- `GET /api/v1/alerts`
- `GET /api/v1/risk-entities`
- `GET /api/v1/analytics`
- `POST /api/v1/transactions/analyze`
- `POST /api/v1/simulator`

## Important

The first backend start can take time because XGBoost and Isolation Forest are trained on the historical dataset. After the model is cached in `models/fraud_model.joblib`, later starts are much faster.


## Hackathon Use Case #17 Alignment

This project implements the Cognizant **Use Case #17 — Real-Time Pseudo-Streaming Credit Card Fraud Detection**:

- Historical anonymized credit-card transactions are split chronologically into train, validation, and stream/test data.
- XGBoost handles supervised fraud detection with class-imbalance weighting.
- Precision-recall/F1 threshold tuning selects the fraud decision threshold.
- Isolation Forest provides anomaly scoring.
- `backend/generator.py` yields test transactions one at a time for pseudo-streaming.
- FastAPI SSE exposes the live stream and `backend/scoring.py` measures model decision latency.
- Account/card-level risk aggregation is exposed through `/api/v1/risk-entities`.
- The dashboard provides Live Feed, Analytics, Alerts, Investigation, and What-If simulation.

### Dataset metadata note

The original anonymized dataset does not contain real card IDs, merchants, devices, or geographic fields. FraudWithLive adds deterministic demonstration metadata for account-level and behavioral-risk visualization; these fields should not be presented as original source-dataset attributes.


## August 20 definitive submission checklist

This is the submission-ready version for Use Case #17. The implementation keeps the
core architecture intact and adds explicit verification for the real-time requirement.

### Direct mapping to Use Case #17

| Requirement | Implementation |
|---|---|
| Train on past transaction data | `backend/ml_engine.py` using the historical ULB/Kaggle dataset |
| Python pseudo-stream | `backend/generator.py::transaction_generator` |
| One transaction at a time | Generator yields one scored transaction before the next row |
| Real-time prediction | `backend/scoring.py` measures per-decision latency |
| `<50 ms` target | Live Feed KPI + `scripts/benchmark_latency.py` |
| High-risk flagging | Risk score, BLOCK/REVIEW decisions and `/api/v1/risk-entities` |
| Anomaly detection | Isolation Forest |
| Class imbalance | XGBoost `scale_pos_weight` |
| Threshold tuning | Precision-recall/F1 threshold selection |

### Final verification

1. Create the virtual environment and install the pinned `requirements.txt`.
2. Start FastAPI on port 8000.
3. Confirm `/health` returns `status: ok`.
4. Start Streamlit on port 8501.
5. Confirm the Live Feed changes from CONNECTING to LIVE and transactions continue arriving.
6. Run `python scripts\benchmark_latency.py --samples 1000`.
7. Record Average, P95, Maximum and `% <50 ms` for the presentation.

### Data transparency

The public credit-card dataset is anonymized and contains the financial ML fields
`Time`, `V1`–`V28`, `Amount` and `Class`. It does not provide real card IDs, cities,
merchants, devices or geographic locations. The UI therefore uses deterministic
demonstration proxy metadata for those display/behavioral fields. The project does
not claim those proxy identities are present in the source dataset.

### Submission hygiene

Do not include a virtual environment, `__pycache__`, a stale SQLite database, or
temporary download files in the final ZIP. Keep the pinned ML versions because the
bundled model was created for scikit-learn 1.9.0 and XGBoost 3.4.1.
