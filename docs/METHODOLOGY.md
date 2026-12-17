# Methodology and safeguards

How each safeguard is implemented (and where it is tested). Measured results are in
`artifacts/reports/final_report.md` after a run, never in this file.

## Before training
- **Dataset validation** - `src/validation.py::validate_dataset` blocks on a missing target, invalid target values,
  missing required columns or empty data; warns on missing/blank values, duplicates, text-typed numerics, constant
  columns and IQR outliers. Output: `artifacts/reports/data_quality_report.{md,json}`. Tests: `tests/test_data.py`.
- **Identifiers excluded** - `customerID` and `Churn` are dropped by `prepare_dataset` and defensively inside
  `ChurnFeatureEngineer`.
- **Leakage review** - engineered features use only same-row inputs available at prediction time; none uses the target.

## Training design
- **Stratified 60/20/20 split**, seed 42 (`src/data.py`). The test split is first scored in the final-evaluation stage.
- **Everything fitted lives inside the pipeline**: `features -> preprocess (impute/encode/scale) -> [sampler] -> model`
  (`src/preprocessing.py`, `src/models.py`). Cross-validation refits all of it per fold.
- **Identical folds** (`StratifiedKFold`, shuffled, seed 42) for the feature-set, model and imbalance comparisons.
- **Feature engineering is justified, not assumed**: baseline vs engineered under identical folds; the report shows the
  gain and its paired standard error (`src/benchmark.py::decide_feature_set`).
- **Imbalance**: none / class weights (`class_weight` or `scale_pos_weight`) / random undersampling / SMOTE, all inside
  training folds. The simplest strategy within an AP tolerance wins, so resampling must earn its place.
- **Optuna** (TPE, seeded) maximises mean CV average precision on training data only. Boosters use early stopping on an
  inner slice of each fold's *training* part. The first trial is the default parameter set, so tuning cannot do worse than
  the defaults on the objective.
- **Model selection** uses validation average precision among tuned candidates; a paired bootstrap reports whether the
  winner is distinguishable from the runner-up.
- **Threshold** is chosen on validation probabilities only: 0.50, best F1, or minimum expected cost
  (`cost_false_negative` vs `cost_false_positive` in `config.yaml`, which are assumptions you should replace).

## Evaluation
- Precision, recall, F1, ROC-AUC, PR-AUC, accuracy, MCC, TP/TN/FP/FN, confusion matrix, classification report.
- Calibration: Brier score, expected calibration error, reliability diagram. Class-weighted or resampled models are
  expected to be over-confident; the report states whether calibration was acceptable.
- Learning curve on the training split only.
- SHAP explanations describe the fitted model; they are associations, not causes.

## Reproducibility
- Fixed seeds everywhere; `model_metadata.json` records library versions, dataset SHA-256, parameters and thresholds.
- `tests/test_training.py::test_pipeline_is_reproducible` re-runs the pipeline and compares the confusion matrix.
