# 🧠 Stress Visualization Dashboard

An **interactive machine learning dashboard** built with **Python, Dash, and Plotly** to visualize, analyze, and predict student stress levels using the `StressLevelDataset.csv` dataset.

## 📋 Table of Contents
1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [Running the Model Trainer](#running-the-model-trainer)
5. [Running the Dashboard](#running-the-dashboard)
6. [When to Retrain the Model](#when-to-retrain-the-model)
7. [Team Guidelines](#team-guidelines)
8. [Dependencies](#dependencies)

## 🧭 Overview

This project has two main components:
1. **Model Training (`model_train.py`)**
2. **Interactive Dashboard (`app/stress_dashboard.py`)**

## 📁 Project Structure

```
StressVisualizationProject/
│
├── app/
│   ├── __init__.py
│   ├── stress_dashboard.py
│   └── utils.py
│
├── data/
│   └── StressLevelDataset.csv
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── feature_names.json
│
├── artifacts/
│   ├── feature_importance.png
│   ├── shap_summary.png
│   ├── metrics.txt
│   └── info.txt
│
├── model_train.py
├── run_dashboard.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

If missing, install manually:

```bash
pip install pandas numpy scikit-learn plotly dash joblib shap matplotlib
```

## 🧠 Running the Model Trainer

```bash
python model_train.py
```

Files generated:
```
models/
 ├── best_model.pkl
 ├── scaler.pkl
 └── feature_names.json

artifacts/
 ├── feature_importance.png
 ├── shap_summary.png
 ├── metrics.txt
 └── info.txt
```

## 📊 Running the Dashboard

```bash
python run_dashboard.py
```

Dashboard will open automatically at `http://127.0.0.1:8050`

## 🔁 When to Retrain the Model

| Situation | Retrain? |
|------------|-----------|
| Dataset changed | ✅ |
| Algorithm or parameters changed | ✅ |
| Dashboard visuals changed | ❌ |

## 👨‍💻 Team Guidelines

- Dataset in `/data/`
- Visual changes → `app/stress_dashboard.py`
- Model logic → `model_train.py`

## 📦 Dependencies

| Library | Purpose |
|----------|----------|
| pandas | Data manipulation |
| numpy | Numerical operations |
| scikit-learn | Machine learning |
| plotly | Visualization |
| dash | Dashboard |
| joblib | Model persistence |
| shap | Explainability |
| matplotlib | Visualization |
