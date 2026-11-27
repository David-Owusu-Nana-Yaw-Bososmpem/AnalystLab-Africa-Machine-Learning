"""
Train baseline + XGBoost models for next-day AAPL return (converted to close) prediction.
"""
import json
import pickle
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_prep import FEATURE_COLS, TARGET_COL, engineer_features, load_raw, time_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def evaluate_price(y_true_price, y_pred_price, prefix=""):
    mae = mean_absolute_error(y_true_price, y_pred_price)
    rmse = np.sqrt(mean_squared_error(y_true_price, y_pred_price))
    r2 = r2_score(y_true_price, y_pred_price)
    return {
        f"{prefix}mae": float(mae),
        f"{prefix}rmse": float(rmse),
        f"{prefix}r2": float(r2),
    }


def run_baseline(train, val, test):
    """Naive baseline: predict next close = today's close (zero return)."""
    print("\n=== Baseline (persistence / zero return) ===")
    results = {}
    preds = {}
    for name, df in [("train", train), ("val", val), ("test", test)]:
        y_true = df["next_close"]
        y_pred = df["curr_close"]  # assume zero return
        m = evaluate_price(y_true, y_pred)
        print(f"{name:5s}  MAE={m['mae']:.4f}  RMSE={m['rmse']:.4f}  R2={m['r2']:.4f}")
        results[name] = m
        preds[name] = y_pred.values
    return results, preds["test"]


def run_xgboost(train, val, test, params=None):
    if params is None:
        params = {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "reg_alpha": 0.5,
            "min_child_weight": 5,
            "objective": "reg:squarederror",
            "random_state": 42,
            "n_jobs": -1,
        }

    X_train = train[FEATURE_COLS]
    y_train = train[TARGET_COL]
    X_val = val[FEATURE_COLS]
    y_val = val[TARGET_COL]
    X_test = test[FEATURE_COLS]
    y_test = test[TARGET_COL]

    model = xgb.XGBRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    # Predict returns then convert to prices
    train_ret = model.predict(X_train)
    val_ret = model.predict(X_val)
    test_ret = model.predict(X_test)

    train_price = train["curr_close"].values * (1 + train_ret)
    val_price = val["curr_close"].values * (1 + val_ret)
    test_price = test["curr_close"].values * (1 + test_ret)

    train_m = evaluate_price(train["next_close"], train_price, "train_")
    val_m = evaluate_price(val["next_close"], val_price, "val_")
    test_m = evaluate_price(test["next_close"], test_price, "test_")

    importance = dict(zip(FEATURE_COLS, [float(x) for x in model.feature_importances_]))

    print("\n=== XGBoost (return model → price) ===")
    print(f"Train MAE={train_m['train_mae']:.4f}  RMSE={train_m['train_rmse']:.4f}  R2={train_m['train_r2']:.4f}")
    print(f"Val   MAE={val_m['val_mae']:.4f}  RMSE={val_m['val_rmse']:.4f}  R2={val_m['val_r2']:.4f}")
    print(f"Test  MAE={test_m['test_mae']:.4f}  RMSE={test_m['test_rmse']:.4f}  R2={test_m['test_r2']:.4f}")
    print(f"Feature importance: {importance}")

    model.save_model(MODELS_DIR / "xgb_aapl_model.json")
    with open(MODELS_DIR / "xgb_aapl_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODELS_DIR / "feature_cols.json", "w") as f:
        json.dump(FEATURE_COLS, f)

    experiment = {
        "run_name": "xgboost_aapl_return",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "params": params,
        "metrics": {**train_m, **val_m, **test_m},
        "feature_importance": importance,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "target": "next_return (converted to next_close for evaluation)",
    }
    with open(MODELS_DIR / "experiment_log.json", "w") as f:
        json.dump(experiment, f, indent=2)

    return model, test_m, test_price, experiment


def main():
    print("Loading & engineering features...")
    raw = load_raw("AAPL")
    feat = engineer_features(raw)
    train, val, test = time_split(feat)
    feat.to_csv(PROJECT_ROOT / "data" / "aapl_features.csv", index=False)

    baseline_results, baseline_preds = run_baseline(train, val, test)
    model, xgb_metrics, xgb_preds, experiment = run_xgboost(train, val, test)

    comparison = {
        "baseline_test_mae": baseline_results["test"]["mae"],
        "baseline_test_rmse": baseline_results["test"]["rmse"],
        "baseline_test_r2": baseline_results["test"]["r2"],
        "xgboost_test_mae": xgb_metrics["test_mae"],
        "xgboost_test_rmse": xgb_metrics["test_rmse"],
        "xgboost_test_r2": xgb_metrics["test_r2"],
        "mae_improvement_pct": (
            (baseline_results["test"]["mae"] - xgb_metrics["test_mae"])
            / baseline_results["test"]["mae"] * 100
        ),
        "rmse_improvement_pct": (
            (baseline_results["test"]["rmse"] - xgb_metrics["test_rmse"])
            / baseline_results["test"]["rmse"] * 100
        ),
    }
    print("\n=== Comparison (test set, price space) ===")
    for k, v in comparison.items():
        print(f"  {k}: {v:.4f}")

    with open(MODELS_DIR / "comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    results = test[["date", "curr_close", "next_close"]].copy()
    results["baseline_pred"] = baseline_preds
    results["xgb_pred"] = xgb_preds
    results.to_csv(MODELS_DIR / "test_predictions.csv", index=False)
    print(f"\nSaved artefacts to {MODELS_DIR}")


if __name__ == "__main__":
    main()
