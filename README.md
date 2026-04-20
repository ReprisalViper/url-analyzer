# Explainable Phishing URL Detection Using Machine Learning

This project trains a phishing URL classifier using engineered lexical and structural URL features.
It compares a baseline, Logistic Regression, Random Forest, and XGBoost, then serves predictions in a Streamlit app.

## Windows-friendly note
This version intentionally avoids the `shap` dependency so it installs cleanly on Python 3.14 without Visual C++ build tools.
Explainability is provided through:
- feature importance charts
- explanation summary charts
- plain-language per-URL explanations

## Setup

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Prepare data

### PhiUSIIL from UCI
```powershell
python -m src.preprocess --source phiusiil --feature-mode url_only --output data/processed/phiusiil_features.csv
```

### LegitPhish after manual download
```powershell
python -m src.preprocess --source legitphish --input data/raw/legitphish/legitphish.csv --feature-mode url_only --output data/processed/legitphish_features.csv
```

### Combine datasets
```powershell
python -m src.preprocess --source combine --combine data/processed/phiusiil_features.csv data/processed/legitphish_features.csv --feature-mode as_is --output data/processed/combined_features.csv
```

## Train
```powershell
python -m src.train --data data/processed/combined_features.csv --run-dir artifacts/run_001 --model all
```

## Evaluate
```powershell
python -m src.evaluate --run-dir artifacts/run_001
```

Outputs go to `artifacts/run_001/metrics/` and include:
- `test_metrics.json`
- `confusion_matrix.png`
- `roc_curve.png`
- `feature_importance.png`
- `explanation_summary.png`

## Predict one URL
```powershell
python -m src.predict --model artifacts/run_001/models/best_model.joblib --url "http://paypa1-login-check.example/secure/update"
```

## Run the Streamlit app
```powershell
streamlit run app/streamlit_app.py
```
