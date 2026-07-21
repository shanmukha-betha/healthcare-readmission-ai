from fastapi import FastAPI
from app.schemas import PatientFeatures, PredictionResponse
from model.predict import predict_readmission

app = FastAPI(
    title="Healthcare Readmission AI",
    description="Educational AI/ML API for hospital readmission risk prediction using synthetic data.",
    version="1.0.0",
)

@app.get("/")
def root():
    return {
        "message": "Healthcare Readmission AI is running",
        "docs": "/docs",
        "health": "/health",
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse)
def predict(features: PatientFeatures):
    return predict_readmission(features.model_dump())
