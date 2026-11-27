"""
FastAPI application for AAPL next-day closing price prediction.
Model predicts next-day return; response converts to price using provided current close.
"""
from pathlib import Path
from typing import List
import json
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "xgb_aapl_model.pkl"
FEATURE_PATH = PROJECT_ROOT / "models" / "feature_cols.json"

app = FastAPI(
    title="AAPL Next-Day Close Predictor",
    description=(
        "Predicts the next trading day's closing price for Apple Inc. (AAPL) "
        "using an XGBoost model trained on 2014-2017 historical data. "
        "For educational / research purposes only. Not financial advice."
    ),
    version="1.1.0",
)

with open(FEATURE_PATH) as f:
    FEATURE_COLS: List[str] = json.load(f)

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


class PredictionRequest(BaseModel):
    curr_close: float = Field(..., gt=0, description="Most recent closing price (day t)")
    ret_1: float = Field(..., description="Previous day's return (close_t / close_{t-1} - 1)")
    hl_range: float = Field(..., ge=0, description="(high-low)/close on day t")
    oc_range: float = Field(..., description="(open-close)/close on day t")
    vol_z: float = Field(..., description="Log-volume z-score (20-day)")
    ma5_ratio: float = Field(..., gt=0, description="close / 5-day MA")
    ma10_ratio: float = Field(..., gt=0, description="close / 10-day MA")
    ma20_ratio: float = Field(..., gt=0, description="close / 20-day MA")
    mom_5: float = Field(..., description="5-day momentum (pct change)")
    mom_10: float = Field(..., description="10-day momentum (pct change)")


class PredictionResponse(BaseModel):
    predicted_next_close: float
    predicted_return: float
    model: str = "XGBoost"
    features_used: List[str]
    disclaimer: str = (
        "This prediction is based solely on historical patterns from 2014-2017 data. "
        "It is not financial advice and should not be used for trading decisions."
    )


@app.get("/")
def root():
    return {
        "message": "AAPL Next-Day Close Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "features": FEATURE_COLS}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    try:
        feature_values = {
            "ret_1": req.ret_1,
            "hl_range": req.hl_range,
            "oc_range": req.oc_range,
            "vol_z": req.vol_z,
            "ma5_ratio": req.ma5_ratio,
            "ma10_ratio": req.ma10_ratio,
            "ma20_ratio": req.ma20_ratio,
            "mom_5": req.mom_5,
            "mom_10": req.mom_10,
        }
        # Build the row in the exact order saved alongside the trained model.
        features = pd.DataFrame([[feature_values[name] for name in FEATURE_COLS]], columns=FEATURE_COLS)
        pred_ret = float(model.predict(features)[0])
        pred_price = req.curr_close * (1 + pred_ret)
        return PredictionResponse(
            predicted_next_close=round(pred_price, 4),
            predicted_return=round(pred_ret, 6),
            features_used=FEATURE_COLS,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
