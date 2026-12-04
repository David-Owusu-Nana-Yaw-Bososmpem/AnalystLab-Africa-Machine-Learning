from pathlib import Path
from typing import Any
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT=Path(__file__).resolve().parents[1]
bundle=joblib.load(ROOT/"artifacts"/"remote_preference_model.joblib")
model=bundle["model"]; FEATURES=bundle["feature_columns"]
LABELS=bundle["class_labels"]
app=FastAPI(title="Remote Work Preference Prediction API",version="1.0.0",
 description="Predicts a respondent's preferred future remote-working category from survey characteristics.")
class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(..., description="Feature names must match the /schema response.")
@app.get("/")
def root():
    return {"message":"Remote Work Preference Prediction API","docs":"/docs","schema":"/schema"}
@app.get("/health")
def health():
    return {"status":"ok","model_loaded":True}
@app.get("/schema")
def schema():
    return {"required_feature_names":FEATURES,"target_classes":LABELS,
            "note":"Provide feature values using the exact column names. Omitted fields are imputed by the trained pipeline."}
@app.post("/predict")
def predict(request: PredictionRequest):
    unknown=set(request.features)-set(FEATURES)
    if unknown:
        raise HTTPException(status_code=422,detail={"unknown_features":sorted(unknown)})
    row={c:request.features.get(c,None) for c in FEATURES}
    try:
        frame=pd.DataFrame([row],columns=FEATURES)
        prediction=str(model.predict(frame)[0])
        result={"predicted_preference":prediction}
        if hasattr(model,"predict_proba"):
            probs=model.predict_proba(frame)[0]
            result["class_probabilities"]={str(c):round(float(p),4) for c,p in zip(model.classes_,probs)}
        return result
    except Exception as exc:
        raise HTTPException(status_code=422,detail=f"Could not process supplied features: {exc}")
