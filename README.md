# Telco Customer Churn Prediction API

An end-to-end machine learning pipeline and containerized RESTful API for predicting telecommunications customer churn using **Scikit-Learn**, **FastAPI**, **Pytest**, and **Docker**.

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── main.py                              # FastAPI application and /predict, /health endpoints
│   ├── model.py                             # Data loading, pipeline training, evaluation, and inference
│   └── utils.py                             # Feature definitions and formatting helpers
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv # Telco Customer Churn dataset (7,043 rows, 21 columns)
├── models/
│   └── churn_pipeline.joblib                # Serialized Scikit-Learn Pipeline (preprocessor + classifier)
├── tests/
│   ├── __init__.py
│   ├── test_api.py                          # Integration tests for API endpoints & validation
│   └── test_model.py                        # Unit tests for data cleaning, training, and inference
├── Dockerfile                               # Container image definition (exposes port 8000)
├── docker-compose.yml                       # Single-command service orchestration
├── requirements.txt                         # Pinned Python dependencies
├── .env.example                             # Environment variable template
└── README.md                                # Project documentation
```

## Model Selection & Evaluation

### Preprocessing Pipeline (`ColumnTransformer`)
- **Numeric Features** (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`):
  - Coerces blank strings in `TotalCharges` (11 rows with `tenure == 0`) to `NaN`.
  - Applies `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
- **Categorical Features** (`gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`):
  - Applies `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.

### Classifier Choice
We selected a **`RandomForestClassifier`** (`n_estimators=300`, `max_depth=10`, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=42`) encapsulated inside a unified `sklearn.pipeline.Pipeline` alongside the `ColumnTransformer`.

Because the Telco dataset is class-imbalanced (~26.5% churners: 1,869 `Yes` vs. 5,174 `No`), `class_weight="balanced"` and tree regularization were chosen to maximize **Recall** (capturing potential churners for retention campaigns) and overall **F1-score** without relying solely on accuracy.

### Test Set Evaluation Metrics (80/20 Stratified Split)

| Metric | Score |
| :--- | :---: |
| **Accuracy** | `0.7566` |
| **Precision** | `0.5279` |
| **Recall** | `0.7834` |
| **F1-score** | `0.6308` |
| **ROC-AUC** | `0.8419` |

---

## Local Development Setup

### 1. Create and Activate a Virtual Environment
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Configure Environment Variables
```bash
cp .env.example .env
```

### 4. Train and Serialize the Model Pipeline
A pre-trained pipeline is already included at `models/churn_pipeline.joblib`. To retrain from the raw CSV and print test metrics:
```bash
python -m app.model
```

### 5. Run the FastAPI Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API documentation is available at `http://localhost:8000/docs`.

### 6. Run the Automated Test Suite
```bash
pytest -v
```

---

## Docker Deployment

### Single-Command Startup with Docker Compose
Build the image and start the API container on port `8000`:
```bash
docker-compose up --build
```
To run in detached mode:
```bash
docker-compose up --build -d
```
To stop the service:
```bash
docker-compose down
```

### Building and Running Directly with Docker
```bash
docker build -t churn-prediction-api .
docker run -p 8000:8000 churn-prediction-api
```

---

## API Usage

### Health Check
```bash
curl -X GET http://localhost:8000/health
```
Response (`200 OK`):
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Predict Customer Churn (`POST /predict`)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 191.0
  }'
```

Response (`200 OK`):
```json
{
  "prediction": "Yes",
  "probability": 0.9027
}
```

### HTTP Status Codes
- `200 OK`: Successful inference returning `prediction` (`"Yes"` / `"No"`) and `probability` (`0.0`–`1.0`).
- `422 Unprocessable Entity`: Missing required fields or invalid field data types/constraints.
- `500 Internal Server Error`: Unexpected failure during model inference.

