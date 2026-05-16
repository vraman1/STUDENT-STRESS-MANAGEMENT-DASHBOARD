# app/utils.py

import os
import json
import joblib
import numpy as np
import pandas as pd

# --- DO NOT import app.utils here ---
# --- Remove any line like: from app.utils import predict_stress ---

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_names.json")

# Load model, scaler, features
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
with open(FEATURES_PATH, "r") as f:
    feature_names = json.load(f)

def predict_stress(input_dict: dict, df_reference: pd.DataFrame) -> float:
    """
    Predict stress based on user inputs.
    """
    feature_vector = []
    for feat in feature_names:
        if feat in input_dict:
            feature_vector.append(input_dict[feat])
        else:
            feature_vector.append(df_reference[feat].mean())

    X_scaled = scaler.transform([feature_vector])
    prediction = model.predict(X_scaled)[0]
    return float(prediction)
