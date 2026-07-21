from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "readmission_model.joblib"

def _load_model():
    if not MODEL_PATH.exists():
        from model.train import train_model
        train_model()
    return joblib.load(MODEL_PATH)

def _explain(features: dict) -> list[str]:
    factors = []

    if features["prior_admissions"] >= 2:
        factors.append("Multiple prior hospital admissions")
    if features["chronic_conditions"] >= 3:
        factors.append("Several chronic conditions")
    if features["discharge_followup_days"] >= 14:
        factors.append("Delayed post-discharge follow-up")
    if features["length_of_stay"] >= 7:
        factors.append("Long hospital stay")
    if features["age"] >= 70:
        factors.append("Older age")
    if features["medication_count"] >= 10:
        factors.append("High medication count")

    return factors[:3] or ["No major rule-based risk factors detected"]

def predict_readmission(features: dict) -> dict:
    artifact = _load_model()
    model = artifact["model"]
    columns = artifact["features"]

    frame = pd.DataFrame([[features[col] for col in columns]], columns=columns)
    risk = float(model.predict_proba(frame)[0, 1])

    if risk >= 0.70:
        level = "High"
    elif risk >= 0.40:
        level = "Moderate"
    else:
        level = "Low"

    return {
        "readmission_risk": round(risk, 4),
        "risk_level": level,
        "top_risk_factors": _explain(features),
        "disclaimer": (
            "Educational demonstration only. This model uses synthetic data "
            "and must not be used for diagnosis or clinical decision-making."
        ),
    }
