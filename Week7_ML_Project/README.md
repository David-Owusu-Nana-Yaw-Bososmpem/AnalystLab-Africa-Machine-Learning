# Track C: Employee Remote-Working Preference Prediction

This repository implements the AnalystLab Africa Week 7 Machine Learning Engineering assignment using the supplied Remote Working Survey 2021 data.

## 1. Problem definition

Predict the respondent's preferred future remote-working arrangement using the 2021 survey question:

> Imagine that COVID-19 is cured or eradicated. Going forward, how much of your work time would you prefer to work remotely?

The raw responses are converted to three classes:

| Class | Rule |
|---|---|
| No remote preference | 0%, including “I would prefer not to work remotely” |
| Some remote preference | Greater than 0% and up to 40% |
| Majority remote preference | Greater than 40% |

“Less than 10% of my time” is represented as 5% for grouping. “About half of my time” is represented as 50%. These are explicit operational assumptions for categorisation, not measured exact values.

## 2. Dataset and preparation

- 2020 survey: 1,507 rows and 73 columns.
- 2021 survey: 1,512 rows and 109 columns.
- Classification uses the 2021 survey only.
- The datasets are separate survey samples. Response ID is not a cross-year employee key.
- Missing target values are excluded. Missing predictors are imputed inside the training pipeline.
- Year of birth is converted to numeric and median-imputed. Other selected survey fields are treated as categorical and mode-imputed, then one-hot encoded.
- The feature list covers respondent/job characteristics, current remote-working arrangements, employer policy/support, time allocation, barriers, wellbeing and self-reported productivity.
- Response ID and all columns containing “prefer” are excluded to prevent direct target leakage. The future-preference target is never used as an input.
- A stratified 80/20 train/test split is used with random_state=42.

The 2020 data is retained for the common data audit and future descriptive comparison. Do not pool the years or claim within-person changes.

## 3. Models and evaluation

Three classifiers are compared:
1. DummyClassifier predicting the most frequent class.
2. Class-weighted Logistic Regression.
3. Class-weighted Random Forest (400 trees).

The held-out test set contains 303 responses. Initial results from the supplied archive:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.604 | 0.201 | 0.333 | 0.251 |
| Logistic Regression | 0.706 | 0.621 | 0.689 | 0.643 |
| Random Forest | 0.729 | 0.687 | 0.691 | 0.689 |

Random Forest is the selected model on this split. The results are a reproducible initial benchmark, not proof of general performance. The smallest class has only 110 records in the full dataset and 22 in the test set, so class-specific metrics can be unstable. Use cross-validation and further tuning before operational use.

## 4. Run locally

Use Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python src/train.py
```

The script reads `data/2021_rws.csv` and writes the trained model and evaluation files to `artifacts/`.

## 5. MLflow tracking

After running the training script:

```bash
mlflow ui
```

In another terminal:

```bash
python src/track_mlflow.py
```

Open the local MLflow UI address printed by the command. The tracking script logs the saved comparison metrics and comparison file. The training run itself does not require MLflow to be installed.

## 6. FastAPI deployment

The pre-trained Random Forest artifact is included in `artifacts/`.

```bash
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

- `GET /health`: model health.
- `GET /schema`: exact feature names and target classes.
- `POST /predict`: predicted class and class probabilities.

Example request (replace the example field with an exact feature name from `/schema`):

```json
{
  "features": {
    "What is your gender?  ": "Female"
  }
}
```

Omitted fields are imputed by the fitted preprocessing pipeline. Unknown feature names are rejected.

## 7. API tests

```bash
pip install pytest httpx
pytest api/test_api.py -q
```

## 8. Deliverables

- `src/train.py`: preprocessing, feature engineering, baseline and model comparison.
- `artifacts/remote_preference_model.joblib`: selected trained pipeline and feature schema.
- `artifacts/model_comparison.csv`: held-out evaluation metrics.
- `artifacts/evaluation_details.json`: class-level reports and confusion matrices.
- `artifacts/confusion_matrices.png`: visual model comparison.
- `src/track_mlflow.py`: experiment metric logging.
- `api/main.py`: FastAPI prediction service.
- `api/test_api.py`: endpoint tests.
- `reports/TECHNICAL_REPORT.md`: technical report and limitations.

## 9. Important limitations

This is a survey-based prediction exercise. The model predicts stated preferences, not actual future employee behaviour. Self-reported productivity is not independently measured output. The data may not represent all workers or countries. The model may encode survey and sampling biases. Do not use predictions to make employment decisions about individuals. Review class-level performance, fairness, data permissions and model drift before any real deployment.
