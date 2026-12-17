# ChurnGuard AI - Run Report

*Generated 2026-11-12 10:05 UTC | mode `fast` | seed 42 | dataset rows 7043*

All values below were measured in this run. Re-run the pipeline to reproduce them.

## 1. Data split

Train 4225 / validation 1409 / test 1409 (stratified). The test split was scored only after the model, its hyper-parameters and the threshold were fixed using training-CV and validation data; the other threshold rules in section 7 are shown for transparency and played no part in the selection.

## 2. Feature engineering decision

| feature_set | model | n_input_features | average_precision_mean | roc_auc_mean | f1_mean |
|---|---|---|---|---|---|
| baseline | LogisticRegression | 19 | 0.6589 | 0.8443 | 0.6207 |
| baseline | LightGBM | 19 | 0.6639 | 0.8442 | 0.6216 |
| engineered | LogisticRegression | 33 | 0.6669 | 0.8449 | 0.6234 |
| engineered | LightGBM | 33 | 0.6604 | 0.8412 | 0.6296 |

Mean AP gain from engineered features: **+0.0023** (paired standard error 0.0044 across folds) -> **engineered features used**. The gain is within two standard errors, so it is **not distinguishable from fold-to-fold noise**; the choice is a tie-break, not evidence of a real improvement.

## 3. Model benchmark (5-fold CV on the training split)

| Rank | Model | PR-AUC | ROC-AUC | F1@0.5 | Recall@0.5 | Precision@0.5 | Fit s/fold |
|---|---|---|---|---|---|---|---|
| 1 | CatBoost | 0.668 ± 0.028 | 0.846 ± 0.014 | 0.629 ± 0.022 | 0.768 ± 0.036 | 0.533 ± 0.019 | 0.57 |
| 2 | LogisticRegression | 0.667 ± 0.038 | 0.845 ± 0.017 | 0.623 ± 0.020 | 0.790 ± 0.036 | 0.515 ± 0.018 | 0.12 |
| 3 | XGBoost | 0.667 ± 0.023 | 0.845 ± 0.014 | 0.632 ± 0.020 | 0.763 ± 0.039 | 0.540 ± 0.011 | 0.22 |
| 4 | RandomForest | 0.664 ± 0.022 | 0.846 ± 0.011 | 0.637 ± 0.015 | 0.722 ± 0.032 | 0.571 ± 0.015 | 0.75 |
| 5 | LightGBM | 0.660 ± 0.021 | 0.841 ± 0.012 | 0.630 ± 0.018 | 0.744 ± 0.037 | 0.546 ± 0.009 | 0.24 |
| 6 | HistGradientBoosting | 0.660 ± 0.023 | 0.842 ± 0.013 | 0.630 ± 0.022 | 0.768 ± 0.037 | 0.535 ± 0.018 | 0.77 |
| 7 | ExtraTrees | 0.650 ± 0.025 | 0.840 ± 0.011 | 0.624 ± 0.013 | 0.715 ± 0.028 | 0.554 ± 0.017 | 0.71 |
| 8 | DecisionTree | 0.606 ± 0.032 | 0.821 ± 0.017 | 0.604 ± 0.017 | 0.773 ± 0.027 | 0.496 ± 0.017 | 0.08 |
| 9 | Dummy | 0.265 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.06 |

## 4. Class-imbalance strategies

| model | strategy | average_precision_mean | f1_mean | recall_mean | precision_mean |
|---|---|---|---|---|---|
| CatBoost | none | 0.6668 | 0.5910 | 0.5308 | 0.6688 |
| CatBoost | class_weight | 0.6684 | 0.6293 | 0.7681 | 0.5334 |
| CatBoost | undersample | 0.6626 | 0.6257 | 0.7922 | 0.5174 |
| CatBoost | smote | 0.6656 | 0.6217 | 0.6057 | 0.6395 |
| LogisticRegression | none | 0.6679 | 0.5951 | 0.5362 | 0.6697 |
| LogisticRegression | class_weight | 0.6669 | 0.6234 | 0.7895 | 0.5155 |
| LogisticRegression | undersample | 0.6630 | 0.6189 | 0.7842 | 0.5118 |
| LogisticRegression | smote | 0.6630 | 0.6232 | 0.7797 | 0.5199 |

Chosen per model (simplest strategy within the AP tolerance): `CatBoost` -> `none`, `LogisticRegression` -> `none`

## 5. Hyper-parameter optimization (Optuna, objective = CV average precision)

| model | strategy | optuna_cv_ap | validation_ap | validation_roc_auc | n_trials | n_pruned | final_fit_s |
|---|---|---|---|---|---|---|---|
| LogisticRegression | none | 0.6646 | 0.6894 | 0.8628 | 10 | 4 | 0.1600 |
| CatBoost | none | 0.6657 | 0.6813 | 0.8601 | 10 | 3 | 0.2200 |

**Selected model: `LogisticRegression`** - highest validation average precision among the tuned candidates. Gap to runner-up `CatBoost`: +0.0081 AP (95% bootstrap CI -0.0064 to +0.0215) - the interval includes zero, so the two models are **statistically indistinguishable** on this data.

```json
{
  "C": 4.5705630998014515
}
```

## 6. Threshold selection (validation data only)

| rule | threshold | precision | recall | f1 | flagged_share | expected_cost |
|---|---|---|---|---|---|---|
| default | 0.5000 | 0.7017 | 0.5535 | 0.6188 | 0.2094 | 923.0000 |
| best_f1 | 0.3500 | 0.5908 | 0.7567 | 0.6635 | 0.3400 | 651.0000 |
| business | 0.2000 | 0.4759 | 0.8984 | 0.6222 | 0.5011 | 560.0000 |

Selected rule: `best_f1` -> threshold **0.35**.

## 7. Final held-out test performance

| rule | selected | threshold | precision | recall | f1 | accuracy | roc_auc | pr_auc | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | False | 0.5000 | 0.6495 | 0.5053 | 0.5684 | 0.7963 | 0.8355 | 0.6492 | 189 | 102 | 185 | 933 |
| best_f1 | True | 0.3500 | 0.5455 | 0.7059 | 0.6154 | 0.7658 | 0.8355 | 0.6492 | 264 | 220 | 110 | 815 |
| business | False | 0.2000 | 0.4634 | 0.8636 | 0.6032 | 0.6984 | 0.8355 | 0.6492 | 323 | 374 | 51 | 661 |

At the selected threshold (0.35): TP=264, TN=815, FP=220, FN=110; precision 0.545, recall 0.706, F1 0.615, ROC-AUC 0.835, PR-AUC 0.649, accuracy 0.766.

## 8. Probability calibration

Test Brier score 0.139, ECE 0.037 (validation ECE 0.030).

Expected calibration error 0.037 is within the configured tolerance (0.05), so no systematic miscalibration was detected on average. The largest single-bin gap is 0.127, however, and bins hold only a few dozen to a few hundred customers, so the estimate is noisy: inspect `calibration_curve_test.png` before treating individual outputs as literal probabilities, and re-check on new data.

## 9. Explainability

Explainer `LinearExplainer` (log-odds scale) on 300 test customers. Most influential features: `tenure`, `MonthlyCharges`, `contract_length_months`, `TotalCharges`, `InternetService_Fiber optic`. See `artifacts/reports/shap_summary.md`. SHAP shows model associations, not causation.

## 10. Limitations

- One public benchmark dataset; results do not guarantee performance on another company's customers.
- Differences between top models are often within one CV standard deviation; treat the ranking as indicative.
- Class-weighted models produce inflated probabilities; use the risk bands for ranking, not as literal probabilities unless calibration is verified.
- SHAP shows associations inside the model, not causes of churn.

## 11. Stage timings (seconds)

| stage | seconds |
|---|---|
| 1. data validation | 0.2 |
| 2. exploratory data analysis | 5.7 |
| 3. stratified split | 0.1 |
| 4. feature-set comparison | 4.5 |
| 5. model benchmark | 23.2 |
| 6. class-imbalance study | 22.1 |
| 7. hyper-parameter optimization | 18.4 |
| 8. model selection and threshold | 3.5 |
| 9. final test evaluation | 0.9 |
| 10. learning curve | 2.4 |
| 11. SHAP explainability | 5.0 |
