"""Offline model-inference and FastAPI endpoint tests (no server process required)."""
import json
import pickle
from pathlib import Path
import sys

import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

MODEL_PATH = PROJECT_ROOT / "models" / "xgb_aapl_model.pkl"
FEATURE_PATH = PROJECT_ROOT / "models" / "feature_cols.json"

with open(FEATURE_PATH, encoding="utf-8") as f:
    FEATURE_COLS = json.load(f)
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Illustrative request values; these are not a live market quote.
sample = {
    "curr_close": 170.0,
    "ret_1": 0.002,
    "hl_range": 0.012,
    "oc_range": -0.001,
    "vol_z": 0.1,
    "ma5_ratio": 1.005,
    "ma10_ratio": 1.01,
    "ma20_ratio": 1.02,
    "mom_5": 0.015,
    "mom_10": 0.03,
}

# Test the saved model directly (offline inference).
feature_row = pd.DataFrame([[sample[name] for name in FEATURE_COLS]], columns=FEATURE_COLS)
pred_ret = float(model.predict(feature_row)[0])
pred_price = sample["curr_close"] * (1 + pred_ret)
assert pd.notna(pred_ret) and pd.notna(pred_price)
print("Offline model-inference test: PASS")
print(f"Features used: {FEATURE_COLS}")
print(f"Predicted return: {pred_ret:.6f}")
print(f"Predicted next close: {pred_price:.4f}")

# Test the actual FastAPI routes in-process without starting Uvicorn.
from main import app  # noqa: E402
client = TestClient(app)
health_response = client.get("/health")
assert health_response.status_code == 200, health_response.text
assert health_response.json()["model_loaded"] is True

predict_response = client.post("/predict", json=sample)
assert predict_response.status_code == 200, predict_response.text
body = predict_response.json()
assert body["features_used"] == FEATURE_COLS
assert pd.notna(body["predicted_next_close"])
print("FastAPI in-process endpoint test: PASS")
print(f"HTTP status: {predict_response.status_code}")
print("Disclaimer:", body["disclaimer"])
