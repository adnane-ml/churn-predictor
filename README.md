# Churn Predictor

> Personal ML Engineering project — Predicting customer churn
> for telecom operators using machine learning

![Python](https://img.shields.io/badge/python-3.11-blue)
![Scikit-learn](https://img.shields.io/badge/model-LogisticRegression-orange)
![FastAPI](https://img.shields.io/badge/api-FastAPI-green)
![Docker](https://img.shields.io/badge/deploy-Docker-blue)
![Status](https://img.shields.io/badge/status-completed-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 🎯 Overview

Machine learning system that predicts the **probability of customer churn**
for a telecom operator, using 19 customer and contract features.

Trained on the IBM Telco Customer Churn dataset (7043 customers).
Best model selected after benchmarking 3 algorithms.
Deployed as a REST API with Docker.

---

## 📊 Results

| Model | AUC-ROC | F1-Score | Status |
|-------|---------|----------|--------|
| **Logistic Regression** | **0.839** | **0.619** | 🏆 Selected |
| Random Forest | ~0.836 | ~0.610 | |
| LightGBM | ~0.835 | ~0.608 | |

> Logistic Regression selected for best F1-Score and interpretability.
> Class imbalance handled with SMOTE (26% churn / 74% no churn).

---

## 🔍 Key Insights (SHAP Analysis)

Top drivers of customer churn:

1. **tenure** — Recent customers (< 12 months) churn the most
2. **Contract** — Month-to-month: 42% churn vs 11% for 2-year contracts
3. **MonthlyCharges** — High bills increase churn risk
4. **InternetService** — Fiber optic customers churn more
5. **TechSupport** — Customers without support churn more

---

## 🚀 Quick start

### Prerequisites
- Python 3.11+
- Docker & docker-compose

### Installation

```bash
# Clone
git clone https://github.com/adnane-ml/churn-predictor.git
cd churn-predictor

# Setup
python -m venv venv
source venv/Scripts/activate  # Windows Git Bash

pip install -r requirements.txt
```

### Run the API

```bash
# Local
uvicorn api.main:app --reload --port 8000

# Docker
docker-compose up
```

Swagger docs: **http://localhost:8000/docs**

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/model/info` | GET | Model metadata and metrics |
| `/predict` | POST | Predict churn probability |

### Example

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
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
    "MonthlyCharges": 85.5,
    "TotalCharges": 171.0
  }'
```

**Response:**
```json
{
  "churn_probability": 0.78,
  "churn_prediction": "Yes",
  "risk_level": "High",
  "timestamp": "2026-05-25T10:00:00"
}
```

---

## 📁 Project structure

churn-predictor/
├── api/
│   └── main.py                    # FastAPI application
├── data/
│   └── telco_churn.csv            # IBM Telco dataset
├── models/
│   ├── churn_model.joblib         # Trained Logistic Regression
│   ├── scaler.joblib              # StandardScaler
│   ├── encoders.joblib            # Label encoders
│   └── feature_names.txt          # 19 features
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory Data Analysis
│   ├── 02_modeling.ipynb          # Model benchmark (LR, RF, LightGBM)
│   └── 03_explainability.ipynb    # SHAP analysis
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md


---

## 🛠️ Tech stack

| Category | Technology |
|----------|------------|
| Language | Python 3.11 |
| ML | scikit-learn, LightGBM |
| Imbalance | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| API | FastAPI, Pydantic v2 |
| Deployment | Docker, docker-compose |

---

## 👤 Author

Software engineer with a background in backend development
(Python, Java, C++), currently building ML Engineering expertise
through end-to-end projects on real-world data.
Open to Data Engineer, AI Backend, and MLOps roles.

---

## 📄 License

MIT License