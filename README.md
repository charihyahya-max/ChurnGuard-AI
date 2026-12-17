# ChurnGuard AI 2.0

**Leakage-safe customer churn prediction for telecom: benchmarking, Optuna tuning, imbalance handling, validation-based
thresholds, calibration checks and SHAP explanations - reproducible with one command.**

> No result in this repository is fabricated or hard-coded. Every number below was measured by running the pipeline
> (see [Measured results](#measured-results) for exactly which run). Your own run regenerates all of them under `artifacts/`.

## 1. Overview and business problem

A telecom operator loses revenue when customers leave. Retention offers cost money, so the operator wants to **rank
customers by churn risk** and contact the right ones. This project predicts `Churn` (1 = leaves, 0 = stays) from account,
service and billing data of the IBM Telco Customer Churn dataset, and focuses on the engineering that makes such a model
trustworthy: no leakage, honest comparison, uncertainty-aware decisions, calibration checks and explanations.

## 2. Dataset

IBM Telco Customer Churn (7,043 customers, 21 columns, about 26.5 % churners). **Not included** - put it at
`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Sources, schema and quirks: [`data/README.md`](data/README.md).
The pipeline validates it automatically (schema, target values, missing/blank values, duplicates, text-typed numbers,
outliers) and refuses to train on a dataset with blocking problems.

## 3. Architecture

```text
CSV -> validate -> clean -> EDA
             |
     stratified split 60 / 20 / 20  (seed 42)
             |
 train (5-fold stratified CV, everything refitted per fold)                validation              test
   |- feature set: baseline vs engineered (identical folds)                  |                      |
   |- benchmark 9 models (mean +/- std)                                      |                      |
   |- imbalance: none / class weights / undersample / SMOTE (in-fold)        |                      |
   |- Optuna on the top-k models (objective: average precision, early stop)  |                      |
   |                                                                         |- pick best candidate |
   |                                                                         |- pick threshold      |
   |                                                                         |                      |- ONE final evaluation
   '- learning curve                                                         |                      |- calibration, SHAP
```

Every model is one scikit-learn-style pipeline: `ChurnFeatureEngineer -> ColumnTransformer (impute, one-hot, optional
scaling) -> [resampler] -> classifier`. Because the whole thing is saved, **prediction applies exactly the training-time
preprocessing** and never retrains.

| Module | Responsibility |
|---|---|
| `src/config.py`, `config.yaml` | settings, fast/full modes, paths, logging |
| `src/data.py`, `src/validation.py` | loading, cleaning, splitting; dataset and prediction-input validation |
| `src/feature_engineering.py`, `src/preprocessing.py` | documented business features; imputation/encoding pipeline |
| `src/models.py`, `src/benchmark.py` | 9 algorithms, imbalance strategies; CV comparisons |
| `src/optimization.py` | Optuna studies, early stopping, importance and history plots |
| `src/evaluation.py` | metrics, thresholds, calibration, learning curve, plots |
| `src/explainability.py` | SHAP for tree, linear and model-agnostic fallbacks |
| `src/eda.py`, `src/reporting.py` | EDA figures; benchmark charts and `final_report.md` |
| `src/train.py`, `src/predict.py` | one-command pipeline; prediction CLI |

## 4. Installation

Python 3.11 or 3.12. All dependencies are pinned in `requirements.txt` (the exact versions of the verified run).

**Windows 11 / PowerShell**

```powershell
.\scripts\setup.ps1            # creates .venv, installs dependencies, runs the tests
```

If script execution is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

**macOS / Linux**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

## 5. Quick start

1. Download the dataset and save it as `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
2. Run the pipeline:

```powershell
.\scripts\run_pipeline.ps1                       # fast mode
.\scripts\run_pipeline.ps1 -Mode full            # more trials, more models tuned
# or, equivalently on any OS:
python -m src.train --data data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv --mode fast
```

3. Read `artifacts/reports/final_report.md`.

| Mode | Tuned models | Optuna trials / model | Trees | Measured wall time* |
|---|---|---|---|---|
| `fast` (default) | top 2 | 10 (3-fold) | 200 | about 70-80 s |
| `full` | top 4 | 50 (5-fold) | 500 | about 9.5 min |

\*single CPU core, `n_jobs=1`, 4 GB RAM sandbox; fast mode targets laptops with 16 GB RAM and needs far less.
Parallelism is off by default (`runtime.n_jobs` in `config.yaml` or `--n-jobs`).

## 6. Commands

| Task | Command |
|---|---|
| Train (fast / full) | `python -m src.train --data <csv> --mode fast` / `--mode full` |
| Override trials / tuned models / seed | `--n-trials 30 --top-k 3 --seed 7` |
| Skip SHAP or EDA | `--skip-shap`, `--skip-eda` |
| Predict | `python -m src.predict --input data/new_customers.csv --output predictions.csv` |
| Tests | `python -m pytest` |
| Lint | `python -m ruff check src tests` |
| Clean generated files | `.\scripts\clean_artifacts.ps1` |
| Exploration | open `notebooks/exploratory_analysis.ipynb` |

Exit codes: `0` ok, `2` file/model not found, `3` invalid data or input.

## 7. Feature engineering

14 documented features (full list: `FEATURE_DOCS` in `src/feature_engineering.py`): tenure group, average monthly spend,
monthly-vs-average ratio, charge per tenure month, service counts (total / protection / streaming), charges per service,
month-to-month flag, contract length, automatic-payment flag, electronic-check flag, fibre-without-support flag, has-family
flag. All are computed row by row from other inputs, never from the target. They are **adopted only if** a baseline vs
engineered comparison on identical folds supports it; the report prints the gain with its paired standard error.

## 8. Measured results

These come from real runs on IBM's `Telco-Customer-Churn.csv` (7,043 rows; SHA-256 `16320c9c...55e91`), seed 42,
Python 3.12.3, libraries as pinned. Full reports: [`docs/example_run_fast.md`](docs/example_run_fast.md),
[`docs/example_run_full.md`](docs/example_run_full.md). **Re-run on your file to confirm** (the hash is stored in
`artifacts/models/model_metadata.json`).

**Benchmark, fast mode (5-fold CV on the 4,225-row training split, mean +/- std):**

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Recall @ 0.5 |
|---|---|---|---|---|
| CatBoost | 0.668 +/- 0.028 | 0.846 +/- 0.014 | 0.629 | 0.768 |
| LogisticRegression | 0.667 +/- 0.038 | 0.845 +/- 0.017 | 0.623 | 0.790 |
| XGBoost | 0.667 +/- 0.023 | 0.845 +/- 0.014 | 0.632 | 0.763 |
| RandomForest | 0.664 +/- 0.022 | 0.846 +/- 0.011 | 0.637 | 0.722 |
| LightGBM | 0.660 +/- 0.021 | 0.841 +/- 0.012 | 0.630 | 0.744 |
| HistGradientBoosting | 0.660 +/- 0.023 | 0.842 +/- 0.013 | 0.630 | 0.768 |
| ExtraTrees | 0.650 +/- 0.025 | 0.840 +/- 0.011 | 0.624 | 0.715 |
| DecisionTree | 0.606 +/- 0.032 | 0.821 +/- 0.017 | 0.604 | 0.773 |
| Dummy (prior) | 0.265 | 0.500 | 0.000 | 0.000 |

The top seven models are **within about one standard deviation of each other**: on this dataset model choice matters far
less than leakage-safe validation and threshold choice. (The Dummy baseline already reaches about 73 % accuracy, which is why
accuracy is never used for selection.)

![Benchmark](docs/images/model_comparison_metrics.png)

**What was decided and why (both modes agree):**

- *Engineered features*: fast mode +0.0023 AP (paired SE 0.0044), full mode +0.0013 (SE 0.0039) - **not distinguishable
  from noise**. They were adopted by the tie-break rule (mean gain > 0), not because they were proven better. Note that
  `avg_monthly_spend` is almost perfectly correlated with `MonthlyCharges` (r = +1.00) in this dataset.
- *Imbalance* (in-fold, AP as criterion): no strategy beat "none" by more than 0.005 AP (best: class weights on CatBoost,
  +0.0052 in full mode); some lowered AP by up to 0.013 (e.g. undersampling XGBoost, SMOTE on random forest). SMOTE never
  improved AP by more than 0.0003 and usually lowered it. With the "simplest strategy within 0.002 AP" rule, `none` was chosen
  for logistic regression, random forest and XGBoost, class weights for CatBoost in full mode. Weighting and resampling shift
  the precision/recall balance at threshold 0.5 (recall up, precision down) but do not improve ranking quality.
- *Model*: **LogisticRegression** had the best validation average precision in both modes, but its margin over the runner-up
  CatBoost (+0.008 fast, +0.006 full) has a 95 % bootstrap interval that includes zero. Treat it as "a simple, interpretable,
  fast model that is as good as the heavier ones here", not as a proven winner.
- *Threshold* (chosen on validation only): best-F1 threshold 0.35 (fast) / 0.38 (full); the cost-based rule with the
  assumed 5:1 false-negative:false-positive cost chose 0.20 / 0.19; both differ strongly from 0.50.

**Held-out test performance of the selected model (used once, after all decisions):**

| Run | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| fast | 0.35 | 0.545 | 0.706 | 0.615 | 0.835 | 0.649 | 264 | 815 | 220 | 110 |
| full | 0.38 | 0.554 | 0.658 | 0.601 | 0.836 | 0.650 | 246 | 837 | 198 | 128 |

For comparison, fast mode at the unselected thresholds on the same test set: 0.50 gives precision 0.650 / recall 0.505 /
F1 0.568; the cost-based 0.20 gives precision 0.463 / recall 0.864 / F1 0.603. Which operating point is right depends on
what a retention offer costs versus a lost customer - edit `threshold.cost_false_negative/positive` in `config.yaml`
(the defaults are illustrative assumptions, not company data) and set `threshold.strategy: business` to use it.

![Threshold trade-offs](docs/images/threshold_tradeoffs_validation.png)

**Calibration.** Test Brier score 0.139; expected calibration error 0.037 (fast) / 0.032 (full), within the configured
0.05 tolerance on average, but the largest single-bin gap is 0.127 (bins hold only dozens of customers). Treat the outputs as
good for *ranking*; verify calibration on new data before reading them as literal probabilities.

![Calibration](docs/images/calibration_curve_test.png)

## 9. Explainability (SHAP)

`src/explainability.py` picks the explainer by model type: `TreeExplainer` (XGBoost, LightGBM, CatBoost, random forest, extra
trees, decision tree), `LinearExplainer` (logistic regression) and a permutation fallback (HistGradientBoosting). Outputs:
global importance, summary, beeswarm, waterfalls for the highest- and lowest-risk customers, a CSV of local contributions,
and `shap_summary.md` with plain-language direction labels and an automatic list of **collinear feature pairs**.

For the fast-mode logistic regression the most influential features are `tenure`, `MonthlyCharges`,
`contract_length_months`, `TotalCharges` and `InternetService_Fiber optic`; longer tenure and longer contracts lower predicted
risk, fibre-optic service and month-to-month contracts raise it. **Caution:** strongly related inputs share credit arbitrarily
(for example the model labels `MonthlyCharges` as risk-lowering although the raw data shows the opposite association), so
read correlated groups together. SHAP shows what the fitted model uses - **associations, not causes**.

![SHAP beeswarm](docs/images/shap_beeswarm.png)

## 10. Example predictions

```powershell
python -m src.predict --input data/new_customers.csv
```

```text
customerID  churn_probability  predicted_churn risk_category  threshold
4003-OCTMP           0.077229                0           Low       0.35
0406-BPDVR           0.267472                0        Medium       0.35
0570-BFQHT           0.474430                1          High       0.35
```

(Real output of the fast-mode model on three held-out customers.) Risk bands are operational: **High** = probability >= the
validation-selected threshold, **Medium** = >= 0.6 x threshold, **Low** otherwise. Input needs the original customer columns;
`customerID` is optional, an optional `Churn` column is ignored, unknown categories and missing values are handled and logged,
missing columns stop with exit code 3.

## 11. Project structure

```text
ChurnGuard-AI/
|- config.yaml  pyproject.toml  Makefile  requirements*.txt  LICENSE
|- README.md  MODEL_CARD.md  CONTRIBUTING.md
|- data/{raw,processed}/ + README.md      (contents git-ignored)
|- src/        config data validation feature_engineering preprocessing models benchmark
|              optimization evaluation explainability eda reporting train predict utils
|- tests/      conftest + test_data, test_preprocessing, test_models_and_benchmark, test_training, test_prediction
|- scripts/    setup.ps1  run_pipeline.ps1  clean_artifacts.ps1
|- notebooks/  exploratory_analysis.ipynb
|- docs/       METHODOLOGY.md  example_run_{fast,full}.md  images/
'- artifacts/  models/ figures/ metrics/ reports/                    (generated, git-ignored)
```

Key artifacts: `models/best_pipeline.joblib`, `preprocessing_pipeline.joblib`, `threshold.json`, `model_metadata.json`
(parameters, feature names, categories seen, library versions, dataset hash), `feature_names.json`, `training_config.json`;
`metrics/*.csv|json` (benchmark, per-fold scores, imbalance, feature sets, Optuna trials/importances/best parameters,
threshold grid, final metrics, calibration, learning curve, SHAP); `figures/*.png` (EDA, benchmark, ROC/PR, confusion,
calibration, learning curve, threshold, Optuna, SHAP); `reports/final_report.md`, `data_quality_report.md`, `shap_summary.md`.

## 12. Testing

`python -m pytest` runs 75 tests in about a minute on synthetic Telco-schema data (the real dataset is not needed): validation,
cleaning, every feature, all 9 algorithms, all imbalance strategies (including that SMOTE only sees training data),
Optuna reproducibility and early stopping, end-to-end artifacts, reproducibility, serialization round-trip, prediction
output contract, unknown categories, missing columns, CLI exit codes, and a **leakage guard** that scrambles the test labels
and asserts that model choice, threshold and benchmark do not change.

## 13. Sharing models and Git hygiene

`.gitignore` excludes datasets (`data/raw/*`, `data/processed/*`, `*.csv`), environments, secrets and all generated artifacts.
Models here are small (the selected pipeline is a few KB), but boosted/forest models can reach tens of MB. Options: keep
models out of Git and attach them to a GitHub Release or object storage (record the dataset hash and `model_metadata.json`
next to them), or use Git LFS:

```bash
git lfs install && git lfs track "artifacts/models/*.joblib"
# then remove the *.joblib and artifacts/models/* lines from .gitignore
```

Only load model files you created or trust: `joblib` uses pickle. Check `git status` before pushing.

## 14. Limitations

- One public, relatively small benchmark dataset; no guarantee on another operator's customers, regions or time periods
  (there is no time variable, so temporal drift cannot be evaluated).
- Model differences are within noise; results depend on the split (seed 42). Use `--seed` and repeated runs for confidence.
- Ranking quality is solid (ROC-AUC about 0.84) but precision is modest: at the selected threshold roughly 45 % of flagged
  customers would not have churned. Whether that is acceptable depends on offer cost.
- The business-threshold costs are placeholders; probabilities are only roughly calibrated.
- Predicts risk, not the cause of churn or the effect of an intervention. The data contain `gender` and `SeniorCitizen`; see
  [`MODEL_CARD.md`](MODEL_CARD.md) for fairness caveats.
- Verified on Linux (Python 3.12.3). The PowerShell scripts were written for Windows 11 but could not be executed in the
  development environment; the Python commands are platform-independent.
- Not evidence of production readiness: no monitoring, drift detection, fairness audit or A/B test of interventions yet.

## 15. Future improvements

Probability calibration (isotonic/Platt on a separate split) with re-verification; repeated or nested CV for tighter model
comparisons; fairness and subgroup analysis; cost-sensitive learning with real retention economics; uplift modelling for
*who responds* to an offer; drift monitoring and scheduled retraining; stability checks of SHAP under collinearity;
optional Git-LFS/MLflow model registry.

## 16. License

MIT - see [`LICENSE`](LICENSE). Check the dataset's own terms separately.
