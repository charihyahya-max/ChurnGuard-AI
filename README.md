# ChurnGuard AI 2.0

### Explainable Customer Churn Prediction with Machine Learning

[![CI](https://github.com/charihyahya-max/ChurnGuard-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/charihyahya-max/ChurnGuard-AI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-75%20Passing-success)
![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-orange)

ChurnGuard AI is an end-to-end machine learning project designed to predict customer churn using the IBM Telco Customer Churn dataset.

The project focuses on building a reliable and reproducible ML workflow through leakage-safe validation, model benchmarking, hyperparameter optimization, imbalance analysis, validation-based threshold selection, calibration checks, and SHAP explainability.

**The goal is not simply to train a predictive model, but to build a transparent and reproducible machine learning pipeline.**

---

## Key Results

Measured on the held-out test set using the selected Logistic Regression model.

| Metric | Fast Mode | Full Mode |
|---|---:|---:|
| ROC-AUC | 0.835 | 0.836 |
| PR-AUC | 0.649 | 0.650 |
| Precision | 0.545 | 0.554 |
| Recall | 0.706 | 0.658 |
| F1-score | 0.615 | 0.601 |
| Decision threshold | 0.35 | 0.38 |

Results come from documented experimental runs with seed 42. They are not guaranteed to reproduce identically in every environment.

## Visual Results

### Model Benchmarking

Comparison of nine machine learning algorithms.

![Model Comparison](docs/images/model_comparison_metrics.png)

### SHAP Explainability

Understanding which features influence model predictions.

![SHAP Beeswarm](docs/images/shap_beeswarm.png)

### Decision Threshold Analysis

Evaluating the trade-off between precision and recall.

![Threshold Tradeoffs](docs/images/threshold_tradeoffs_validation.png)

### Model Evaluation

Confusion matrix and probability calibration on the held-out test set.

![Confusion Matrix](docs/images/confusion_matrix_test.png)

![Calibration Curve](docs/images/calibration_curve_test.png)

### Exploratory Data Analysis

![Contract Analysis](docs/images/eda_contract_analysis.png)

---

## Project Highlights

- **Data validation:** schema checks, missing values, duplicates, invalid values, and data quality reporting.
- **Feature engineering:** 14 documented business-oriented features.
- **Model benchmarking:** comparison of 9 machine learning algorithms.
- **Cross-validation:** stratified 5-fold evaluation with preprocessing refitted inside each fold.
- **Imbalance analysis:** class weights, undersampling, SMOTE, and no resampling.
- **Hyperparameter optimization:** Optuna studies with early stopping.
- **Decision optimization:** threshold selection using validation data only.
- **Calibration analysis:** Brier score and expected calibration error.
- **Explainable AI:** SHAP global and local feature explanations.
- **Reproducibility:** saved pipelines, metadata, configuration, and dataset hash.
- **Automated testing:** 75 tests.
- **Continuous integration:** GitHub Actions.

## Architecture

```text
Raw Dataset
    |
    v
Data Validation & Cleaning
    |
    v
Exploratory Data Analysis
    |
    v
Stratified Train / Validation / Test Split
    |
    v
Feature Engineering & Preprocessing
    |
    v
Model Benchmarking (9 Models)
    |
    v
Imbalance Analysis
    |
    v
Optuna Optimization
    |
    v
Validation-Based Model Selection
    |
    v
Threshold Selection
    |
    v
Final Test Evaluation
    |
    +-------------------+
    |                   |
    v                   v
Calibration        SHAP Explainability
    |                   |
    +---------+---------+
              |
              v
       Reports & Artifacts
```

The complete methodology is documented in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Dataset

This project uses the IBM Telco Customer Churn dataset:

- 7,043 customer records
- 21 columns
- Approximately 26.5% churners
- Binary churn target

The dataset is not included in this repository.

Place the CSV file at:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

See [`data/README.md`](data/README.md) for dataset information and validation details.

## Installation

**Requirements:** Python 3.11, 3.12 or 3.13.

### Windows â€” PowerShell

```powershell
git clone https://github.com/charihyahya-max/ChurnGuard-AI.git
cd ChurnGuard-AI

.\scripts\setup.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### macOS / Linux

```bash
git clone https://github.com/charihyahya-max/ChurnGuard-AI.git
cd ChurnGuard-AI

python -m venv .venv
source .venv/bin/activate

pip install -r requirements-dev.txt
```

## Quick Start

1. Download the IBM Telco Customer Churn dataset.
2. Place it in `data/raw/`.
3. Run the training pipeline.

### Fast mode

```powershell
.\scripts\run_pipeline.ps1
```

### Full mode

```powershell
.\scripts\run_pipeline.ps1 -Mode full
```

### Cross-platform Python command

```bash
python -m src.train \
  --data data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --mode fast
```

Generated reports are available in:

```text
artifacts/reports/final_report.md
```

## Prediction

Use the trained pipeline to predict churn for new customers:

```bash
python -m src.predict \
  --input data/new_customers.csv \
  --output predictions.csv
```

Prediction output includes:

- Churn probability
- Predicted churn label
- Risk category
- Applied decision threshold

## Explainability

ChurnGuard AI uses SHAP to inspect model behavior and understand feature contributions.

Supported explanation approaches include:

- Tree-based SHAP explanations
- Linear model explanations
- Model-agnostic fallback explanations
- Global feature importance
- Local customer-level explanations

Correlated features can share attribution, and SHAP explanations describe model associations rather than causal effects.

## Testing & Code Quality

Run the automated test suite:

```bash
python -m pytest
```

Run Ruff:

```bash
python -m ruff check src tests
```

The tests cover data validation, preprocessing, feature engineering, model training, leakage safeguards, reproducibility, serialization, and prediction behavior.

## Project Structure

```text
ChurnGuard-AI/
|
â”œâ”€â”€ .github/workflows/    # Continuous integration
â”œâ”€â”€ data/                 # Dataset instructions
â”œâ”€â”€ docs/                 # Methodology, reports, images
â”œâ”€â”€ notebooks/            # Exploratory analysis
â”œâ”€â”€ scripts/              # Automation scripts
â”œâ”€â”€ src/                  # ML pipeline implementation
â”œâ”€â”€ tests/                # Automated tests
â”œâ”€â”€ artifacts/            # Generated outputs (git-ignored)
|
â”œâ”€â”€ config.yaml
â”œâ”€â”€ pyproject.toml
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ requirements-dev.txt
â”œâ”€â”€ MODEL_CARD.md
â”œâ”€â”€ CONTRIBUTING.md
â”œâ”€â”€ Makefile
â””â”€â”€ README.md
```

## Limitations

This project is an experimental machine learning system, not a production-ready churn platform.

- Evaluation uses one public telecom dataset.
- Performance may vary with different data distributions and random seeds.
- Business threshold costs are illustrative assumptions.
- Probability calibration requires further validation on new data.
- No production monitoring, drift detection, or A/B testing is implemented.
- Predictions identify churn risk, not the causal reasons for customer churn.

See [`MODEL_CARD.md`](MODEL_CARD.md) for additional model limitations and fairness considerations.

## Documentation

| Resource | Description |
|---|---|
| [Methodology](docs/METHODOLOGY.md) | ML methodology and validation strategy |
| [Fast Run Report](docs/example_run_fast.md) | Fast experiment results |
| [Full Run Report](docs/example_run_full.md) | Full experiment results |
| [Model Card](MODEL_CARD.md) | Intended use, limitations, and fairness |
| [Contributing](CONTRIBUTING.md) | Contribution guidelines |

## Future Improvements

- FastAPI prediction service
- Docker deployment
- Data drift monitoring
- Fairness and subgroup evaluation
- Experiment tracking and model versioning
- Cost-sensitive learning using real retention economics
- Uplift modeling for retention optimization

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).

Dataset licensing and usage terms should be checked separately.

---

**Developed by [Yahya Charih](https://github.com/charihyahya-max)**

[GitHub Repository](https://github.com/charihyahya-max/ChurnGuard-AI)