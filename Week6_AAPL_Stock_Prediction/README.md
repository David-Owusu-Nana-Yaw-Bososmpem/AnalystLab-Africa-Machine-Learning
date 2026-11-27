# AAPL Stock Price Prediction and Machine Learning Deployment

**Programme:** AnalystLab Africa — Experience Lab Internship Programme, Week 6  
**Track:** Machine Learning Engineering  
**Selected stock:** Apple Inc. (AAPL)  
**Prediction target:** Next trading day's closing price, modelled through next-day return  
**Source data period:** 2014-01-02 to 2017-12-29

## Project overview

This project develops and evaluates an XGBoost regression model to estimate AAPL's next-trading-day closing price using historical daily price and volume information. The model predicts the next-day percentage return and converts that estimate into a closing-price prediction. A persistence baseline (next close = current close) is included for comparison. The trained model is served through a FastAPI application.

The prediction point is the close of trading day *t*. Every feature in row *t* is calculated using information available through that day's close, while the target is the return from close *t* to close *t+1*. Features are **not shifted an additional day**; the target is already shifted forward by one trading day.

**Important:** This is an educational and research project. Historical performance does not guarantee future results. Predictions are not investment advice and should not be used as trading recommendations.

## Project structure

```text
sp500_ml_project/
├── data/
│   ├── sp500_prices.csv          # Original multi-symbol dataset
│   └── aapl_features.csv         # AAPL engineered features and target
├── src/
│   ├── data_prep.py              # Data loading, feature engineering, time split
│   └── train_model.py            # Baseline and XGBoost training/evaluation
├── models/
│   ├── xgb_aapl_model.pkl        # Serialized XGBoost model for Python inference
│   ├── xgb_aapl_model.json       # XGBoost native model format
│   ├── feature_cols.json         # Model input feature order
│   ├── comparison.json           # Baseline vs XGBoost test metrics
│   ├── experiment_log.json       # Parameters, metrics and feature importance
│   └── test_predictions.csv      # Test-period predictions
├── api/
│   ├── main.py                   # FastAPI application
│   └── test_api.py               # Offline and in-process API tests
├── notebooks/
│   └── aapl_prediction_analysis.ipynb
├── reports/
│   └── technical_report.pdf
├── requirements.txt
└── README.md
```

## Setup

Python 3.10 or later is recommended. From the project root:

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Reproduce data preparation and model training

Run these commands from the project root:

```bash
python src/data_prep.py
python src/train_model.py
```

The training script regenerates the processed feature file and model artefacts in `data/` and `models/`. The split is chronological (70% training, 15% validation, 15% testing); observations are not randomly shuffled.

## Feature definitions and target alignment

| Feature | Definition at close of day *t* |
|---|---|
| `ret_1` | Close-to-close return ending on day *t* |
| `hl_range` | (High − Low) / Close on day *t* |
| `oc_range` | (Open − Close) / Close on day *t* |
| `vol_z` | 20-day rolling z-score of log volume |
| `ma5_ratio` | Close / 5-day moving average |
| `ma10_ratio` | Close / 10-day moving average |
| `ma20_ratio` | Close / 20-day moving average |
| `mom_5` | Five-trading-day close momentum |
| `mom_10` | Ten-trading-day close momentum |

The target is:

```python
next_return = close.pct_change().shift(-1)
next_close = close.shift(-1)
```

Thus, features dated *t* predict the next trading day's return and closing price. The rolling indicators require an initial lookback period, so early rows are removed when missing values are dropped.

## Latest test-set results

The following results were regenerated after correcting feature/target alignment. Metrics are in price units (USD).

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence baseline | 1.4268 | 1.9756 | 0.9580 |
| XGBoost | 1.4310 | 1.9751 | 0.9580 |

The XGBoost model has slightly higher MAE than the persistence baseline, while its RMSE is marginally lower. The differences are very small; the results do not establish a meaningful predictive advantage for XGBoost. The high R² largely reflects the use of absolute price levels, which typically change relatively little from one trading day to the next.

**Test feature dates:** 2017-05-30 to 2017-12-28. Each row predicts the following trading day's close, so the corresponding target dates run from 2017-05-31 to 2017-12-29.

## Run the API

From the project root, start the server with:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive Swagger documentation: http://127.0.0.1:8000/docs  
Health check: http://127.0.0.1:8000/health

Example `POST /predict` request body (illustrative inputs, not a live quote):

```json
{
  "curr_close": 170.0,
  "ret_1": 0.002,
  "hl_range": 0.012,
  "oc_range": -0.001,
  "vol_z": 0.1,
  "ma5_ratio": 1.005,
  "ma10_ratio": 1.01,
  "ma20_ratio": 1.02,
  "mom_5": 0.015,
  "mom_10": 0.03
}
```

The response includes the predicted return, predicted next close, feature names and an educational-use disclaimer.

## Test the model and API

With dependencies installed, run from the project root:

```bash
python api/test_api.py
```

This script checks direct offline model inference and exercises the `/health` and `/predict` routes in-process using FastAPI's test client. To test a separately running server, use the Swagger page or send an HTTP request to `/predict`.

## Limitations

- The dataset ends in December 2017 and does not represent current market conditions.
- The source dataset contains OHLCV fields; it does not provide an adjusted-close column. Corporate actions may therefore affect comparability across time.
- Only AAPL and one-day-ahead predictions are studied. Results do not automatically generalise to other securities or horizons.
- The model uses technical price/volume features only; it excludes company fundamentals, macroeconomic variables, news and sentiment.
- A chronological holdout provides one historical test window; additional walk-forward evaluation would be useful.
- Neither the baseline nor XGBoost should be interpreted as a reliable trading signal.

## Author

AnalystLab Africa — Experience Lab Internship Programme, Week 6 (Machine Learning Engineering Track).
