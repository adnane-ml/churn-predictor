"""
Churn Predictor API
"""

from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


########SETUP########
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

app = FastAPI(title="Churn Predictor API",
              version="1.0",
              description = "Predicts customer churn probability for telecom operators.")


model = None
scaler = None
encoders = None
feature_names = None


########LOAD ARTIFACTS########
try:
    model = joblib.load(MODELS_DIR / "churn_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    encoders = joblib.load(MODELS_DIR / "encoders.joblib")
    feature_names = (MODELS_DIR / "feature_names.txt").read_text().splitlines()
    feature_names = [f for f in feature_names if f]  # strip any blank lines
    print(f"Model loaded successfully | {len(feature_names)} features")

except Exception as e:
    print(f"Model not loaded : {e}")


########SCHEMAS########
class ChurnRequest(BaseModel):
    gender: str                    # "Male" or "Female"
    SeniorCitizen: int             # 0 or 1
    Partner: str                   # "Yes" or "No"
    Dependents: str                # "Yes" or "No"
    tenure: int                    # months (0-72)
    PhoneService: str              # "Yes" or "No"
    MultipleLines: str             # "Yes", "No", "No phone service"
    InternetService: str           # "DSL", "Fiber optic", "No"
    OnlineSecurity: str            # "Yes", "No", "No internet service"
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str                  # "Month-to-month", "One year", "Two year"
    PaperlessBilling: str          # "Yes" or "No"
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

class ChurnResponse(BaseModel):
    churn_probability: float
    churn_prediction: str
    risk_level: str
    timestamp: str

########ENDPOINTS########
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded":model is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/model/info")
def model_info():
    return {
        "model_type" : "Logistic Regression",
        "n_features" : len(feature_names) if feature_names else 0,
        "metrics" : { 
            "auc_roc":   0.8391,
            "f1_score":  0.6191,
        },
        "dataset" : "IBM Telco Customer Churn (7043 Clients)",
        "benchmark" : "Best of 3 models: LR, Random Forest, LightGBM",
    }

@app.post("/predict", response_model=ChurnResponse)
def predict(req : ChurnRequest):
    if model is None:
        raise HTTPException(status_code=503,detail="Model not loaded")
    
    # Construire le DataFrame
    input_dict = req.model_dump()
    df_input = pd.DataFrame([input_dict])

    # Encode all categorical columns that have a saved encoder.
    # Note: pandas 2.x uses StringDtype ('str') for string columns,
    # so checking dtype == object is unreliable — iterate encoders instead.
    for col in encoders:
        if col in df_input.columns:
            try:
                df_input[col] = encoders[col].transform(df_input[col])
            except ValueError:
                # Unseen label: fall back to the most-frequent class (index 0)
                df_input[col] = 0
    
    # Ordonner les colonnes
    df_input = df_input[feature_names]

    # Scaler
    X_scaled = scaler.transform(df_input)

    #Prediction
    proba = model.predict_proba(X_scaled)[0][1]
    pred = "Yes" if proba >=0.5 else "No"
    risk = "High" if proba >=0.7 else "Medium" if proba >=0.4 else "Low"

    return ChurnResponse(
        churn_probability = round(proba, 4),
        churn_prediction  = pred,
        risk_level        = risk,
        timestamp         = datetime.now().isoformat(),
    )