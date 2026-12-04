# Technical Report: Employee Remote-Working Preference Prediction

## Executive summary

This project builds a three-class classifier from the 2021 Remote Working Survey. The target is respondents' stated preference for future remote-working time. A Random Forest achieved 72.9% accuracy and 0.689 macro F1 on a stratified 20% holdout test set, compared with 60.4% accuracy and 0.251 macro F1 for a majority-class baseline. These results are an initial benchmark and require further validation.

## 1. Business problem and intended users

HR professionals and organizational decision-makers need a structured way to understand employee preferences for remote work. A survey-based classifier can help summarize patterns and support workforce-policy discussions. It must not be used as a substitute for directly consulting employees or as an individual employment decision tool.

## 2. Data inspection

The archive provides 1,507 records and 73 columns for 2020, and 1,512 records and 109 columns for 2021. Neither dataset contains duplicate Response ID values. The 2020 file has 1,958 missing cells (1.78% of all cells); the 2021 file has 30,191 missing cells (18.32%). The 2021 survey includes management-only questions and other conditional items, which explains some high missingness. Missingness must be interpreted in light of who was asked each question.

The two survey datasets have different structures and reference periods. They are separate samples, and Response ID is only a within-file response identifier. This modelling task uses 2021 only.

## 3. Target engineering

The target question asks how much of respondents' work time they would prefer to work remotely if COVID-19 were cured or eradicated. The observed classes are:

| Class | Count | Share |
|---|---:|---:|
| No remote preference | 110 | 7.28% |
| Some remote preference | 488 | 32.28% |
| Majority remote preference | 914 | 60.45% |

The “less than 10%” response is mapped to 5% and “about half” to 50% to operationalize the requested grouping. The categories are defined as 0%, greater than 0% through 40%, and greater than 40%. There are no missing target values in the supplied 2021 data.

## 4. Feature preparation and leakage controls

The modelling features represent age/year of birth, gender, tenure, industry, occupation, organization size, household and location characteristics, current remote-work frequency, current employer policies and support, time-use responses, barriers, wellbeing and self-reported productivity. The Response ID is excluded. All columns whose names contain “prefer” are excluded, as are the target question and other preference questions. This reduces direct leakage from closely related preference answers.

Year of birth is numeric and median-imputed. Other selected fields are categorical, mode-imputed and one-hot encoded. Imputation and encoding are fitted within each training pipeline, so test data does not determine preprocessing parameters.

## 5. Model design

The data is split into 80% training and 20% test data using stratification and random seed 42. Three models are evaluated:
- Dummy majority-class baseline.
- Logistic Regression with class weights.
- Random Forest with 400 trees, minimum leaf size 3 and balanced subsampling weights.

## 6. Evaluation

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.604 | 0.201 | 0.333 | 0.251 |
| Logistic Regression | 0.706 | 0.621 | 0.689 | 0.643 |
| Random Forest | 0.729 | 0.687 | 0.691 | 0.689 |

Random Forest has the best overall holdout accuracy and macro F1 among the tested models. The baseline predicts only the majority class and therefore has zero recall for the two smaller classes. Random Forest has more balanced class-level results, although the “Some remote preference” class remains less accurately identified than the majority class. Refer to `artifacts/evaluation_details.json` and `artifacts/confusion_matrices.png` for detailed metrics.

## 7. Experiment tracking

`src/track_mlflow.py` logs model names, target-category definitions, accuracy, macro precision, macro recall, macro F1 and the model comparison file. Run the training script first, then execute the MLflow tracking script.

## 8. API

The FastAPI service loads the saved Random Forest pipeline. It exposes health, schema and prediction endpoints. The prediction endpoint validates unknown feature names, applies the same fitted preprocessing steps, and returns the predicted class and class probabilities. Interactive documentation is available at `/docs` after starting Uvicorn.

## 9. Validation and acceptance criteria

1. Target mapping must account for all nonmissing target responses and produce the documented class counts.
2. The model comparison must include a majority baseline and at least two fitted classifiers evaluated on the same stratified holdout.
3. The saved pipeline must load and return one of the three declared classes.
4. API health and schema endpoints must respond successfully; invalid feature names must return HTTP 422.
5. All reported metrics must be reproducible from the supplied CSV and fixed random seed.

## 10. Limitations and next steps

The model predicts stated preferences, not actual future working arrangements. Survey answers are self-reported and may be affected by selection and response bias. The smallest class is relatively small, so its test-set metrics are uncertain. A single train/test split does not establish stability. Recommended next steps are repeated stratified cross-validation, hyperparameter tuning, feature-importance review, class-wise calibration, subgroup error analysis where ethically and statistically justified, and monitoring for changes in survey populations and policy context. Any real-world deployment requires privacy, fairness and governance review.
