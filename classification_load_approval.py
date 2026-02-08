
"""Train and track a Loan Approval classifier with MLflow.

Assignment goals covered in this script:
1) Explore, visualize, preprocess tabular data.
2) Build/tune/evaluate an sklearn classifier.
3) Track experiments with MLflow.
4) Save a reproducible model artifact (preprocessing + model in one pipeline).
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
plt.switch_backend("agg")


# ---------------- Configuration ----------------
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_RATIO_OF_REMAINING = 0.17647  # ~70/15/15 split overall
MIN_DEPLOY_ACCURACY = 0.90
EXPERIMENT_NAME = "loan_approval_classification"

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_approval_dataset.csv"
OUTPUT_DIR = BASE_DIR / "results_loan_pipeline"
MODEL_PATH = OUTPUT_DIR / "best_model.joblib"
META_PATH = OUTPUT_DIR / "model_metadata.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_plot(fig: plt.Figure, filename: str) -> Path:
    """Save a matplotlib figure and return path."""
    path = OUTPUT_DIR / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize columns/values and clean raw dataset."""
    df = df.copy()
    df.columns = df.columns.str.strip()

    object_cols = df.select_dtypes(include="object").columns.tolist()
    for col in object_cols:
        df[col] = df[col].astype(str).str.strip()

    duplicated = int(df.duplicated().sum())
    if duplicated > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    if "loan_id" in df.columns:
        df = df.drop(columns=["loan_id"])

    return df


def generate_eda_artifacts(df: pd.DataFrame) -> List[Path]:
    """Create and return EDA artifact files."""
    artifacts: List[Path] = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if numeric_cols:
        fig = df[numeric_cols].hist(figsize=(14, 8), bins=30)
        # hist returns array of axes; save current figure
        artifacts.append(save_plot(plt.gcf(), "numeric_histograms.png"))

        for col in numeric_cols:
            f = plt.figure(figsize=(7, 2.5))
            sns.boxplot(x=df[col])
            plt.title(f"Boxplot - {col}")
            artifacts.append(save_plot(f, f"boxplot_{col}.png"))

        if len(numeric_cols) > 1:
            corr = df[numeric_cols].corr(numeric_only=True)
            f = plt.figure(figsize=(10, 8))
            sns.heatmap(corr, cmap="coolwarm", annot=True, fmt=".2f")
            plt.title("Correlation Heatmap")
            artifacts.append(save_plot(f, "correlation_heatmap.png"))

    return artifacts


def prepare_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare features and target with explicit semantic mapping.

    Target mapping:
    - accepted/approved -> 1
    - rejected -> 0
    """
    target_col = "loan_status"
    if target_col not in df.columns:
        raise ValueError("Expected target column 'loan_status' not found.")

    y_raw = df[target_col].astype(str).str.strip().str.lower()
    y = y_raw.map({"approved": 1, "accepted": 1, "rejected": 0})
    if y.isna().any():
        bad_values = sorted(y_raw[y.isna()].unique().tolist())
        raise ValueError(f"Unexpected target labels found: {bad_values}")

    X = df.drop(columns=[target_col])
    return X, y.astype(int)


def build_pipeline(X: pd.DataFrame) -> Tuple[Pipeline, Dict[str, List]]:
    """Build preprocessing + classifier pipeline and hyperparameter grid."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    model = LogisticRegression(max_iter=1500, random_state=RANDOM_STATE)
    pipeline = ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", model),
        ]
    )

    param_grid = {
        "clf__C": [0.1, 1.0, 5.0, 10.0],
        "clf__class_weight": [None, "balanced"],
        "clf__solver": ["lbfgs"],
    }
    return pipeline, param_grid


def evaluate_split(name: str, model, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    """Evaluate one split and persist reports/plots."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, y_prob)),
    }

    report_path = OUTPUT_DIR / f"{name}_classification_report.txt"
    report_path.write_text(classification_report(y, y_pred), encoding="utf-8")

    cm = confusion_matrix(y, y_pred)
    f = plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_plot(f, f"confusion_{name}.png")

    return metrics


def run_training() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    mlflow.set_experiment(EXPERIMENT_NAME)

    raw_df = pd.read_csv(DATA_PATH)
    df = clean_dataframe(raw_df)
    X, y = prepare_features_target(df)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VAL_RATIO_OF_REMAINING,
        stratify=y_train_val,
        random_state=RANDOM_STATE,
    )

    pipeline, param_grid = build_pipeline(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )

    with mlflow.start_run(run_name="loan_approval_logreg_pipeline"):
        mlflow.log_param("dataset_path", str(DATA_PATH))
        mlflow.log_param("rows", int(df.shape[0]))
        mlflow.log_param("features", int(X.shape[1]))
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("test_size", TEST_SIZE)

        eda_artifacts = generate_eda_artifacts(df)
        for artifact in eda_artifacts:
            mlflow.log_artifact(str(artifact))

        snapshot_path = OUTPUT_DIR / "data_snapshot.csv"
        df.sample(min(1000, len(df)), random_state=RANDOM_STATE).to_csv(snapshot_path, index=False)
        mlflow.log_artifact(str(snapshot_path))

        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        mlflow.log_param("best_params", json.dumps(grid.best_params_))
        mlflow.log_metric("best_cv_accuracy", float(grid.best_score_))

        train_metrics = evaluate_split("train", best_model, X_train, y_train)
        val_metrics = evaluate_split("val", best_model, X_val, y_val)
        test_metrics = evaluate_split("test", best_model, X_test, y_test)

        for split, metric_map in {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        }.items():
            for metric_name, value in metric_map.items():
                mlflow.log_metric(f"{split}_{metric_name}", value)

        for artifact_name in [
            "train_classification_report.txt",
            "val_classification_report.txt",
            "test_classification_report.txt",
            "confusion_train.png",
            "confusion_val.png",
            "confusion_test.png",
        ]:
            mlflow.log_artifact(str(OUTPUT_DIR / artifact_name))

        joblib.dump(best_model, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.sklearn.log_model(best_model, "loan_approval_pipeline_model")

        metadata = {
            "model_type": "LogisticRegression",
            "target_mapping": {"rejected": 0, "accepted": 1},
            "features": X.columns.tolist(),
            "metrics": {
                "train": train_metrics,
                "val": val_metrics,
                "test": test_metrics,
            },
            "minimum_required_test_accuracy": MIN_DEPLOY_ACCURACY,
        }
        META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(META_PATH))

        if test_metrics["accuracy"] < MIN_DEPLOY_ACCURACY:
            raise RuntimeError(
                f"Model rejected for deployment: test accuracy {test_metrics['accuracy']:.4f} "
                f"is below required {MIN_DEPLOY_ACCURACY:.2f}."
            )

        print("Training complete.")
        print(f"Best params: {grid.best_params_}")
        print(f"Test metrics: {test_metrics}")
        print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    run_training()
