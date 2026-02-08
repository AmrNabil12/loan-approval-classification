# Loan Approval Classification (Accepted vs Rejected)

End-to-end ML project for tabular classification using the **Loan Approval dataset** with a production-oriented workflow:

- EDA + preprocessing
- model training/tuning/evaluation with scikit-learn
- experiment tracking with MLflow
- model artifact persistence (preprocessing + model in one pipeline)
- FastAPI serving with validated request/response schemas (Pydantic)
- Docker containerization

---

## 1) Project Structure

```text
Classification Task/
├── app.py                              # FastAPI app (health + single + batch prediction routes)
├── classification_load_approval.py     # Training + tuning + MLflow tracking pipeline
├── test_api.py                         # API tests (pytest + FastAPI TestClient)
├── loan_approval_dataset.csv           # Dataset
├── requirements.txt                    # Dependencies
├── Dockerfile                          # Container build
├── results_loan_pipeline/              # Training outputs (plots, reports, model, metadata)
│   ├── best_model.joblib
│   ├── model_metadata.json
│   ├── *_classification_report.txt
│   └── confusion_*.png / EDA plots
└── mlruns/                             # MLflow tracking artifacts
```

---

## 2) Problem Definition

- **Task**: Binary classification for loan status
- **Target**: `loan_status`
- **Classes**:
  - `Accepted/Approved` → 1
  - `Rejected` → 0
- **Deployment acceptance criterion**: test accuracy **>= 90%**

The training script enforces this threshold and raises an error if the model is below 90%.

---

## 3) Preprocessing & Modeling Summary

Implemented in `classification_load_approval.py`:

1. **Data cleaning**
   - Strip spaces from column names and text values
   - Remove duplicates
   - Drop identifier column `loan_id`

2. **Target preparation**
   - Explicit mapping for robust binary labels:
     - approved/accepted → 1
     - rejected → 0

3. **Feature preprocessing**
   - Numeric: median imputation + standard scaling
   - Categorical: most-frequent imputation + one-hot encoding (`handle_unknown="ignore"`)

4. **Class imbalance handling**
   - `SMOTE` in pipeline (imblearn)

5. **Modeling**
   - Logistic Regression
   - Hyperparameter tuning with `GridSearchCV` + `StratifiedKFold`

6. **Evaluation**
   - Train/validation/test split (~70/15/15)
   - Metrics: accuracy, precision, recall, F1, ROC-AUC
   - Artifacts: confusion matrices + classification reports

7. **Reproducible artifact**
   - Save full pipeline (`best_model.joblib`) including preprocessing + model
   - Save `model_metadata.json` with metrics, features, and target mapping

---

## 4) MLflow Tracking

The training script logs:

- Parameters (dataset path, split config, best hyperparameters)
- Metrics (CV + train/val/test)
- Artifacts (EDA plots, confusion matrices, reports, model, metadata)
- MLflow model (`mlflow.sklearn.log_model`)

Run MLflow UI:

```bash
mlflow ui
```

Open: `http://127.0.0.1:5000`

---

## 5) Local Setup & Run

### A) Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### B) Train model

```bash
python classification_load_approval.py
```

Expected outputs:

- `results_loan_pipeline/best_model.joblib`
- `results_loan_pipeline/model_metadata.json`
- classification reports + plots
- MLflow run under `mlruns/`

### C) Run API

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open:

- Swagger docs: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`

---

## 6) API Endpoints

### `GET /health`
Returns service/model status.

### `GET /model-info`
Returns model path and saved metadata.

### `POST /predict`
Single prediction.

Request example:

```json
{
  "no_of_dependents": 2,
  "income_annum": 5000000,
  "loan_amount": 1500000,
  "loan_term": 36,
  "cibil_score": 720,
  "residential_assets_value": 5000000,
  "commercial_assets_value": 2000000,
  "luxury_assets_value": 500000,
  "bank_asset_value": 900000,
  "education": "Graduate",
  "self_employed": "No"
}
```

Response example:

```json
{
  "prediction": "Approved",
  "probability_approved": 0.94,
  "threshold": 0.5
}
```

### `POST /predict/batch`

```json
{
  "items": [
    {
      "no_of_dependents": 2,
      "income_annum": 5000000,
      "loan_amount": 1500000,
      "loan_term": 36,
      "cibil_score": 720,
      "residential_assets_value": 5000000,
      "commercial_assets_value": 2000000,
      "luxury_assets_value": 500000,
      "bank_asset_value": 900000,
      "education": "Graduate",
      "self_employed": "No"
    }
  ]
}
```

---

## 7) Testing

Run unit/API tests:

```bash
pytest -q
```

Manual quick test with curl:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"no_of_dependents\":2,\"income_annum\":5000000,\"loan_amount\":1500000,\"loan_term\":36,\"cibil_score\":720,\"residential_assets_value\":5000000,\"commercial_assets_value\":2000000,\"luxury_assets_value\":500000,\"bank_asset_value\":900000,\"education\":\"Graduate\",\"self_employed\":\"No\"}"
```

---

## 8) Docker

### Build image

```bash
docker build -t loan-approval-api:latest .
```

### Run container

```bash
docker run --rm -p 8000:8000 loan-approval-api:latest
```

Access docs at `http://127.0.0.1:8000/docs`.

---

## 9) Notes on Performance Requirement (>=90%)

Current project artifacts in `results_loan_pipeline/` show test accuracy above 90%.
After any retraining, always verify metrics in:

- `results_loan_pipeline/test_classification_report.txt`
- MLflow run metrics

Deployment should proceed only when `test_accuracy >= 0.90`.
