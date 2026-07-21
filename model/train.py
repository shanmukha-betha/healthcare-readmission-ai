from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

RANDOM_STATE = 42
MODEL_PATH = Path(__file__).resolve().parent / "readmission_model.joblib"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "synthetic_patients.csv"

def generate_synthetic_data(n_samples: int = 2500) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)

    age = rng.integers(18, 91, n_samples)
    prior_admissions = rng.poisson(1.2, n_samples).clip(0, 10)
    length_of_stay = rng.integers(1, 16, n_samples)
    chronic_conditions = rng.poisson(2.0, n_samples).clip(0, 10)
    discharge_followup_days = rng.integers(0, 31, n_samples)
    medication_count = rng.integers(0, 16, n_samples)

    logit = (
        -3.2
        + 0.025 * (age - 50)
        + 0.45 * prior_admissions
        + 0.08 * length_of_stay
        + 0.35 * chronic_conditions
        + 0.08 * discharge_followup_days
        + 0.04 * medication_count
    )
    probability = 1 / (1 + np.exp(-logit))
    readmitted = rng.binomial(1, probability)

    return pd.DataFrame({
        "age": age,
        "prior_admissions": prior_admissions,
        "length_of_stay": length_of_stay,
        "chronic_conditions": chronic_conditions,
        "discharge_followup_days": discharge_followup_days,
        "medication_count": medication_count,
        "readmitted": readmitted,
    })

def train_model():
    df = generate_synthetic_data()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    features = [
        "age",
        "prior_admissions",
        "length_of_stay",
        "chronic_conditions",
        "discharge_followup_days",
        "medication_count",
    ]

    X = df[features]
    y = df["readmitted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 3))
    print(classification_report(y_test, predictions))

    joblib.dump(
        {"model": model, "features": features},
        MODEL_PATH
    )
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()
