from model.predict import predict_readmission

def test_prediction_output():
    patient = {
        "age": 72,
        "prior_admissions": 3,
        "length_of_stay": 8,
        "chronic_conditions": 4,
        "discharge_followup_days": 18,
        "medication_count": 11,
    }

    result = predict_readmission(patient)

    assert 0.0 <= result["readmission_risk"] <= 1.0
    assert result["risk_level"] in {"Low", "Moderate", "High"}
    assert isinstance(result["top_risk_factors"], list)
