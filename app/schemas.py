from pydantic import BaseModel, Field

class PatientFeatures(BaseModel):
    age: int = Field(..., ge=18, le=100)
    prior_admissions: int = Field(..., ge=0, le=20)
    length_of_stay: int = Field(..., ge=1, le=60)
    chronic_conditions: int = Field(..., ge=0, le=15)
    discharge_followup_days: int = Field(..., ge=0, le=60)
    medication_count: int = Field(..., ge=0, le=30)

class PredictionResponse(BaseModel):
    readmission_risk: float
    risk_level: str
    top_risk_factors: list[str]
    disclaimer: str
