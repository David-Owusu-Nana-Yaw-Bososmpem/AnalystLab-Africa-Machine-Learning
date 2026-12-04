# Project structure

- `data/`: supplied 2020 and 2021 survey CSV files.
- `references/`: original assignment PDFs.
- `src/train.py`: end-to-end data preparation, model training and evaluation.
- `src/track_mlflow.py`: MLflow metric logging.
- `api/main.py`: FastAPI service.
- `api/test_api.py`: API tests.
- `artifacts/`: fitted model, metrics, audit outputs and confusion matrix.
- `reports/`: technical report and dataset audit.
