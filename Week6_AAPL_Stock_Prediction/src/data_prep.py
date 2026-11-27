"""
Data preparation and feature engineering for AAPL next-day close prediction.
Uses relative features to handle non-stationarity of absolute prices.
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "sp500_prices.csv"
PROCESSED_PATH = Path(__file__).resolve().parents[1] / "data" / "aapl_features.csv"

FEATURE_COLS = [
    "ret_1",          # return ending on the current feature date
    "hl_range",       # (high-low)/close on the current feature date
    "oc_range",       # (open-close)/close on the current feature date
    "vol_z",          # log volume z-score over 20 days
    "ma5_ratio",      # current close / 5-day moving average
    "ma10_ratio",
    "ma20_ratio",
    "mom_5",          # 5-day momentum
    "mom_10",
]
TARGET_COL = "next_return"   # we predict return, then convert to price


def load_raw(symbol: str = "AAPL") -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["symbol"] == symbol].copy()
    df = df.sort_values("date").reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create stationary relative features using only past information."""
    out = df.copy()
    out["ret_1"] = out["close"].pct_change()
    out["hl_range"] = (out["high"] - out["low"]) / out["close"]
    out["oc_range"] = (out["open"] - out["close"]) / out["close"]
    out["log_vol"] = np.log1p(out["volume"])
    out["vol_z"] = (out["log_vol"] - out["log_vol"].rolling(20).mean()) / out["log_vol"].rolling(20).std()
    out["ma_5"] = out["close"].rolling(5).mean()
    out["ma_10"] = out["close"].rolling(10).mean()
    out["ma_20"] = out["close"].rolling(20).mean()
    out["ma5_ratio"] = out["close"] / out["ma_5"]
    out["ma10_ratio"] = out["close"] / out["ma_10"]
    out["ma20_ratio"] = out["close"] / out["ma_20"]
    out["mom_5"] = out["close"].pct_change(5)
    out["mom_10"] = out["close"].pct_change(10)

    # Features are calculated from data through the close of day t. They are
    # therefore available at the prediction point for the next trading day.
    # Do not shift them: the target below is already aligned to day t+1.

    # Target: next day's return
    out["next_return"] = out["close"].pct_change().shift(-1)
    # Also keep next_close and current close for evaluation in price space
    out["next_close"] = out["close"].shift(-1)
    out["curr_close"] = out["close"]

    out = out.dropna().reset_index(drop=True)
    return out


def time_split(df: pd.DataFrame, train_ratio=0.70, val_ratio=0.15):
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test


def main():
    print("Loading AAPL data...")
    raw = load_raw("AAPL")
    print(f"Raw rows: {len(raw)}, date range: {raw['date'].min().date()} → {raw['date'].max().date()}")
    print("Missing values:\n", raw.isnull().sum())

    print("\nEngineering features...")
    feat = engineer_features(raw)
    print(f"Feature rows after dropna: {len(feat)}")
    print(f"Date range: {feat['date'].min().date()} → {feat['date'].max().date()}")

    feat.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved processed data → {PROCESSED_PATH}")

    train, val, test = time_split(feat)
    print(f"\nSplit sizes — train: {len(train)}, val: {len(val)}, test: {len(test)}")
    print(f"Train: {train['date'].min().date()} → {train['date'].max().date()}")
    print(f"Val:   {val['date'].min().date()} → {val['date'].max().date()}")
    print(f"Test:  {test['date'].min().date()} → {test['date'].max().date()}")


if __name__ == "__main__":
    main()
