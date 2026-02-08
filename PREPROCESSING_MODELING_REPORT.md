# Preprocessing and Modeling Report

## Dataset
- File: `loan_approval_dataset.csv`
- Task: binary classification of `loan_status` (`Accepted/Approved` vs `Rejected`)

## Data Preparation
1. Stripped whitespace from column names and string values.
2. Removed duplicate rows.
3. Dropped identifier column `loan_id`.
4. Converted target to binary:
   - accepted/approved → 1
   - rejected → 0

## EDA Artifacts Generated
- Numeric histograms
- Numeric boxplots for each numerical feature
- Correlation heatmap
- Data snapshot CSV

All artifacts are saved in `results_loan_pipeline/` and logged in MLflow.

## Preprocessing Pipeline
- Numeric features:
  - `SimpleImputer(strategy="median")`
  - `StandardScaler()`
- Categorical features:
  - `SimpleImputer(strategy="most_frequent")`
  - `OneHotEncoder(handle_unknown="ignore")`

Implemented with `ColumnTransformer` inside a single reproducible pipeline.

## Imbalance Handling
- `SMOTE(random_state=42)` applied in the training pipeline before classification.

## Model and Tuning
- Classifier: `LogisticRegression(max_iter=1500, random_state=42)`
- Tuning: `GridSearchCV` with `StratifiedKFold(5)`
- Grid:
  - `C`: [0.1, 1.0, 5.0, 10.0]
  - `class_weight`: [None, "balanced"]
  - `solver`: ["lbfgs"]

## Evaluation Protocol
- Stratified split into train/validation/test (~70/15/15).
- Reported metrics:
  - accuracy
  - precision
  - recall
  - F1-score
  - ROC-AUC
- Generated artifacts:
  - classification report text files
  - confusion matrix plots for train/val/test

## Deployment Gate
- Required threshold: **test accuracy >= 0.90**.
- Training script enforces this and raises an error if threshold is not met.

## Tracking and Reproducibility
- MLflow logs params, metrics, and artifacts.
- Saved outputs:
  - `results_loan_pipeline/best_model.joblib`
  - `results_loan_pipeline/model_metadata.json`

These two files are used by the FastAPI app for reproducible serving.
