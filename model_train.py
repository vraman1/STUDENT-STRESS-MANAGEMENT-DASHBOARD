"""
model_train.py
Train & evaluate stress-level models for the dashboard.

Outputs:
- models/best_model.pkl            (pickled sklearn-like model)
- models/scaler.pkl                (feature scaler)
- artifacts/feature_importance.png
- artifacts/shap_summary.png
- artifacts/roc_curve.png
- artifacts/metrics.txt            (metrics summary)
"""

import os
import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    mean_squared_error, r2_score
)

# ==========================================
# 🔧 Setup
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "StressLevelDataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
ART_DIR = os.path.join(BASE_DIR, "artifacts")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

print("📂 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"✅ Dataset loaded successfully — Shape: {df.shape}")

# ==========================================
# 🧹 Preprocessing
# ==========================================
# Identify target column
target = "stress_level"
X = df.drop(columns=[target])
y = df[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 🧮 Model Selection
# ==========================================
# Check if it's classification or regression
is_classification = y.nunique() <= 10 and y.dtype in [np.int64, np.int32, np.int16]

if is_classification:
    print("🔎 Detected classification task.")
    model = RandomForestClassifier(random_state=42, n_estimators=200)
else:
    print("📈 Detected regression task.")
    model = RandomForestRegressor(random_state=42, n_estimators=200)

# ==========================================
# 🚀 Train Model
# ==========================================
print("🏋️ Training model...")
model.fit(X_train_scaled, y_train)

# ==========================================
# 🎯 Evaluate Model
# ==========================================
print("📊 Evaluating model...")
if is_classification:
    y_pred = model.predict(X_test_scaled)
    model_accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"✅ Model Accuracy: {model_accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Save metrics
    with open(os.path.join(ART_DIR, "metrics.txt"), "w") as f:
        f.write("Classification Model Performance\n")
        f.write(f"Accuracy: {model_accuracy:.4f}\n")
        f.write(f"F1 Score: {f1:.4f}\n\n")
        f.write("Detailed Report:\n")
        f.write(classification_report(y_test, y_pred))
else:
    y_pred = model.predict(X_test_scaled)
    rmse = mean_squared_error(y_test, y_pred, squared=False)
    r2 = r2_score(y_test, y_pred)
    model_accuracy = r2

    print(f"✅ Model R² Score: {r2:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # Save metrics
    with open(os.path.join(ART_DIR, "metrics.txt"), "w") as f:
        f.write("Regression Model Performance\n")
        f.write(f"R2: {r2:.4f}\n")
        f.write(f"RMSE: {rmse:.4f}\n")

# ==========================================
# 💾 Save Model, Scaler, and Metadata
# ==========================================
model_path = os.path.join(MODEL_DIR, "best_model.pkl")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
feature_path = os.path.join(MODEL_DIR, "feature_names.json")
summary_path = os.path.join(ART_DIR, "model_summary.json")

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)

with open(feature_path, "w") as f:
    json.dump(list(X.columns), f)

# Save summary JSON
with open(summary_path, "w") as f:
    json.dump({"model_accuracy": model_accuracy}, f, indent=4)

print(f"💾 Model saved to {model_path}")
print(f"💾 Scaler saved to {scaler_path}")

# ==========================================
# 🔍 Feature Importance Plot
# ==========================================
print("📊 Generating feature importance plot...")
if hasattr(model, "feature_importances_"):
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    plt.figure(figsize=(10, 5))
    plt.barh(np.array(X.columns)[sorted_idx], importances[sorted_idx], color="#FF8A65")
    plt.gca().invert_yaxis()
    plt.title("Feature Importance", fontsize=14)
    plt.xlabel("Importance", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(ART_DIR, "feature_importance.png"), dpi=300)
    plt.close()
    print("✅ Saved feature importance plot.")

# ==========================================
# 🌈 SHAP Summary Plot
# ==========================================
print("🧩 Generating SHAP summary plot...")
try:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)
    plt.figure(figsize=(10, 5))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(ART_DIR, "shap_summary.png"), dpi=300)
    plt.close()
    print("✅ Saved SHAP summary plot.")
except Exception as e:
    print(f"⚠️ SHAP summary skipped: {e}")

# ==========================================
# 🧾 Info File
# ==========================================
with open(os.path.join(ART_DIR, "info.txt"), "w") as f:
    f.write(f"Model saved: {model_path}\n")
    f.write(f"Feature count: {len(X.columns)}\n")
    f.write(f"Accuracy / R2: {model_accuracy:.4f}\n")

print("\n🎉 Training complete!")
print("Artifacts generated in:", ART_DIR)
