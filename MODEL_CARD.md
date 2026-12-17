# Model Card - ChurnGuard AI 2.0

*Version 2.0.0. Numbers are from real runs described below; regenerate them with your own run
(`artifacts/reports/final_report.md`).*

## Model details

| | |
|---|---|
| Task | binary classification: will a telecom customer churn? (`Churn` = 1) |
| Selected model (verified runs) | logistic regression inside a pipeline of feature engineering, imputation, one-hot encoding and scaling |
| Selection | best validation average precision among Optuna-tuned candidates (top models by CV average precision) |
| Candidates compared | Dummy, Logistic Regression, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, LightGBM, CatBoost |
| Output | churn probability, class at a validation-selected threshold, risk band (High / Medium / Low) |
| Reproducibility | seed 42; library versions, parameters, thresholds and dataset SHA-256 stored in `artifacts/models/model_metadata.json` |

The pipeline may select a different algorithm on a different dataset or seed; this card describes what was measured on the
IBM Telco dataset. In both measured runs the winner was logistic regression, but its lead over CatBoost was **not
statistically distinguishable** (95 % bootstrap interval for the validation AP difference included zero).

## Intended use

- Ranking existing customers of a telecom operator by relative churn risk to prioritise retention outreach.
- Educational and portfolio demonstration of leakage-safe ML engineering.

**Not intended for:** fully automated decisions with legal or significant financial effect on individuals; use on other
industries or populations without re-validation; inferring *why* a customer churns; estimating the effect of an offer.

## Training data

IBM Telco Customer Churn sample dataset: 7,043 customers, 19 usable features after removing `customerID` and the target
(demographics, subscribed services, contract, billing, tenure, charges), 26.5 % churners. Split stratified 60 / 20 / 20
(4,225 / 1,409 / 1,409). Single snapshot, no timestamps. It is a sample/benchmark dataset, not a real operator's production data.
`TotalCharges` blanks (customers with `tenure == 0`, 11 rows) are set to 0 by a deterministic rule; other missing values are
imputed with training statistics.

## Evaluation methodology

- All fitting (feature steps, imputation, encoding, resampling, early stopping) is inside pipelines and happens on training
  data or training folds only.
- Model comparison: 5-fold stratified CV on the training split, identical folds, mean and standard deviation reported.
- Hyper-parameters: Optuna (seeded TPE), objective = CV average precision, training data only.
- Model choice and decision threshold: validation split only. The threshold rule was best F1 (alternatives: 0.50 and a
  cost-based rule with *assumed* 5:1 cost ratio).
- Final evaluation: the untouched test split, scored once after all decisions. A test with scrambled test labels verifies
  that selection does not depend on test data.
- Metrics: precision, recall, F1, ROC-AUC, PR-AUC, accuracy, MCC, confusion-matrix counts, Brier score, ECE, reliability curve.

## Performance (measured, IBM `Telco-Customer-Churn.csv`, seed 42)

Held-out test set (1,409 customers, 374 churners):

| Run | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Accuracy | TP / FP / FN / TN |
|---|---|---|---|---|---|---|---|---|
| fast mode | 0.35 | 0.545 | 0.706 | 0.615 | 0.835 | 0.649 | 0.766 | 264 / 220 / 110 / 815 |
| full mode | 0.38 | 0.554 | 0.658 | 0.601 | 0.836 | 0.650 | 0.769 | 246 / 198 / 128 / 837 |

- Reference points: a majority-class dummy has PR-AUC 0.265 and ROC-AUC 0.5; the strongest CV models are all about 0.84-0.85
  ROC-AUC and 0.65-0.67 PR-AUC, with fold standard deviations of 0.02-0.04.
- Calibration (fast run): Brier 0.139, ECE 0.037 (tolerance 0.05), largest single-bin gap 0.127. Probabilities rank well but
  should be re-checked before being read as literal risk.
- Learning curve (fast run): cross-validated AP was still rising slightly at the full training size (0.631 at 704 rows,
  0.665 at 2,816 rows), so more data could help a little.
- Uncertainty: with 1,409 test customers, single-split metrics carry noticeable sampling error (differences of about 0.01-0.02
  between runs here come from different tuned parameters and thresholds, not from reproducibility problems: the same
  configuration reproduces the same confusion matrix exactly).

## Explainability

SHAP (`LinearExplainer` for the logistic model) shows the model relies mostly on tenure, contract length, monthly/total charges
and fibre-optic internet. Longer tenure and longer contracts are associated with lower predicted risk; fibre-optic service and
month-to-month contracts with higher. Strongly correlated inputs (e.g. `MonthlyCharges` and `avg_monthly_spend`, r = +1.00) share
credit arbitrarily, so single-feature directions can be misleading. These are model associations, **not causal effects**.

## Limitations

- Single public dataset; generalisation to other operators, countries or time periods is untested (no temporal validation).
- Precision at the operating point is modest: about 45 % of customers flagged on the test set did not churn.
- Differences among the top models are within noise; the choice of logistic regression reflects a tie broken on one
  validation split.
- Cost assumptions for the business threshold are placeholders, not measured economics.
- No monitoring, drift detection, fairness audit or intervention experiment has been performed. **This model is not claimed
  to be production-ready.**
- Verified on Linux with Python 3.12; Windows scripts not executed in the development environment.

## Ethical considerations

- **Sensitive and proxy attributes.** The data include `gender` and `SeniorCitizen`, and other features may act as proxies
  (e.g. payment method, dependents). No subgroup performance or fairness analysis has been performed. Before real use,
  measure error rates by group and consider removing or constraining sensitive attributes.
- **Impact of decisions.** Use risk scores to *offer* help or incentives, not to withhold service or worsen terms for
  high-risk customers. Keep a human in the loop and let customers contest decisions.
- **Privacy.** Customer-level data and scores are personal data; follow applicable data-protection law, minimise retention, and
  never commit data or models trained on private data to public repositories.
- **Interpretation.** Feature importance and SHAP values must not be presented as reasons customers leave.
- **Feedback loops.** Acting on predictions changes future churn data; retrain and re-validate periodically.

## How to update this card

Re-run `python -m src.train`; replace the performance table with the new `artifacts/reports/final_report.md` values and keep
the run mode, seed, dataset hash and date next to them.
