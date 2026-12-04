    "Some remote preference",
    "Majority remote preference",
]

for name, values in results.items():
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({
            "project": "Week 7 Remote Working Survey",
            "task": "multiclass_classification",
            "target": "future_remote_work_preference",
        })

        mlflow.log_param("model_name", name)
        mlflow.log_param(
            "target_categories",
            "No remote; Some remote (0-40%); Majority remote (>40%)",
        )
        mlflow.log_param("test_split", 0.20)
        mlflow.log_param("random_state", 42)

        if name == "logistic_regression":
            mlflow.log_params({
                "max_iter": 2000,
                "class_weight": "balanced",
                "estimator": "LogisticRegression",
            })
        elif name == "random_forest":
            mlflow.log_params({
                "n_estimators": 400,
                "min_samples_leaf": 3,
                "class_weight": "balanced_subsample",
                "random_state": 42,
                "estimator": "RandomForestClassifier",
            })
        elif name == "majority_baseline":
            mlflow.log_param("strategy", "most_frequent")

        metric_names = (
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
        )
        mlflow.log_metrics({
            metric: float(values[metric])
            for metric in metric_names
            if metric in values
        })

        # Save the complete per-class report as a JSON artifact.
        if "classification_report" in values:
            mlflow.log_dict(
                values["classification_report"],
                "evaluation/classification_report.json",
            )

        # Save the confusion matrix as both a CSV and a PNG artifact.
        if "confusion_matrix" in values:
            cm = np.asarray(values["confusion_matrix"])
            cm_csv = ARTIFACTS / f"{name}_confusion_matrix.csv"
            np.savetxt(cm_csv, cm, delimiter=",", fmt="%d")
            mlflow.log_artifact(str(cm_csv), artifact_path="evaluation")

            fig, ax = plt.subplots(figsize=(7, 6))
            image = ax.imshow(cm, interpolation="nearest")
            ax.figure.colorbar(image, ax=ax)
            ax.set(
                xticks=np.arange(len(class_labels)),
                yticks=np.arange(len(class_labels)),
                xticklabels=class_labels,
                yticklabels=class_labels,
                xlabel="Predicted label",
                ylabel="True label",
                title=f"{name.replace('_', ' ').title()} confusion matrix",
            )
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
            threshold = cm.max() / 2 if cm.size else 0
            for row in range(cm.shape[0]):
                for col in range(cm.shape[1]):
                    ax.text(
                        col, row, str(cm[row, col]),
                        ha="center", va="center",
                        color="white" if cm[row, col] > threshold else "black",
                    )
            fig.tight_layout()
            image_path = ARTIFACTS / f"{name}_confusion_matrix.png"
            fig.savefig(image_path, dpi=150)
            plt.close(fig)
            mlflow.log_artifact(str(image_path), artifact_path="evaluation")

        # Log the trained sklearn pipeline for the two fitted ML models.
        if name in {"logistic_regression", "random_forest"}:
            model_path = ARTIFACTS / f"{name}.joblib"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"{model_path} is missing. Add the model-saving line "
                    "to src/train.py, then rerun 'py src/train.py'."
                )
            trained_model = joblib.load(model_path)
            mlflow.sklearn.log_model(
                sk_model=trained_model,
                name="trained_model",
            )

        if COMPARISON_FILE.exists():
            mlflow.log_artifact(str(COMPARISON_FILE), artifact_path="comparison")

        # Log the original combined confusion-matrix figure if available.
        combined_cm = ARTIFACTS / "confusion_matrices.png"
        if combined_cm.exists():
            mlflow.log_artifact(str(combined_cm), artifact_path="evaluation")

        print(f"Logged {name}: " + ", ".join(
            f"{metric}={values[metric]:.4f}"
            for metric in metric_names if metric in values
        ))

print(f"Finished logging runs to experiment: {experiment.name}")
print("Open the MLflow UI and select the experiment to compare the runs.")
