# Healthcare Readmission AI

Healthcare Readmission AI is an end-to-end machine-learning project that predicts hospital readmission risk using synthetic patient data.

## Why This Project

Hospital readmission prediction is a practical healthcare analytics use case. This repository demonstrates how to build, train, test, and serve a machine-learning model through a production-style API.

## Features

- Generates a synthetic healthcare dataset
- Trains a Random Forest classifier
- Evaluates accuracy and ROC-AUC
- Serves predictions through FastAPI
- Returns low, moderate, or high risk
- Provides simple explainable risk factors
- Includes automated tests and Docker support

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Pydantic
- Pytest
- Docker

## Project Structure

```text
healthcare-readmission-ai/
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── model/
│   ├── __init__.py
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_prediction.py
├── data/
├── Dockerfile
├── requirements.txt
├── sample_request.json
└── README.md
```

## Run Locally

### 1. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python -m model.train
```

### 4. Start the API

```bash
uvicorn app.main:app --reload
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## Example Request

```json
{
  "age": 72,
  "prior_admissions": 3,
  "length_of_stay": 8,
  "chronic_conditions": 4,
  "discharge_followup_days": 18,
  "medication_count": 11
}
```

## Example Response

```json
{
  "readmission_risk": 0.7812,
  "risk_level": "High",
  "top_risk_factors": [
    "Multiple prior hospital admissions",
    "Several chronic conditions",
    "Delayed post-discharge follow-up"
  ],
  "disclaimer": "Educational demonstration only. This model uses synthetic data and must not be used for diagnosis or clinical decision-making."
}
```

## Run Tests

```bash
pytest
```

## Run with Docker

```bash
docker build -t healthcare-readmission-ai .
docker run -p 8000:8000 healthcare-readmission-ai
```

## Responsible AI

This project uses synthetic data only. It is intended for education and portfolio demonstration. It must not be used for diagnosis, treatment, or real clinical decision-making.

## Future Improvements

- Add SHAP explainability
- Add MLflow experiment tracking
- Add model drift monitoring
- Add Streamlit dashboard
- Add GitHub Actions CI
- Deploy to AWS

## Author

Shanmukha Satyadev Betha
