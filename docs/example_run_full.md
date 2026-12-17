# ChurnGuard AI - Run Report

*Generated 2026-11-12 10:01 UTC | mode `full` | seed 42 | dataset rows 7043*

All values below were measured in this run. Re-run the pipeline to reproduce them.

## 1. Data split

Train 4225 / validation 1409 / test 1409 (stratified). The test split was scored only after the model, its hyper-parameters and the threshold were fixed using training-CV and validation data; the other threshold rules in section 7 are shown for transparency and played no part in the selection.

## 2. Feature engineering decision

| feature_set | model | n_input_features | average_precision_mean | roc_auc_mean | f1_mean |
|---|---|---|---|---|---|
| baseline | LogisticRegression | 19 | 0.6589 | 0.8443 | 0.6207 |
| baseline | LightGBM | 19 | 0.6477 | 0.8360 | 0.6218 |
| engineered | LogisticRegression | 33 | 0.6669 | 0.8449 | 0.6234 |
| engineered | LightGBM | 33 | 0.6423 | 0.8335 | 0.6093 |

Mean AP gain from engineered features: **+0.0013** (paired standard error 0.0039 across folds) -> **engineered features used**. The gain is within two standard errors, so it is **not distinguishable from fold-to-fold noise**; the choice is a tie-break, not evidence of a real improvement.

## 3. Model benchmark (5-fold CV on the training split)

| Rank | Model | PR-AUC | ROC-AUC | F1@0.5 | Recall@0.5 | Precision@0.5 | Fit s/fold |
|---|---|---|---|---|---|---|---|
| 1 | LogisticRegression | 0.667 ± 0.038 | 0.845 ± 0.017 | 0.623 ± 0.020 | 0.790 ± 0.036 | 0.515 ± 0.018 | 0.10 |
| 2 | RandomForest | 0.664 ± 0.021 | 0.846 ± 0.011 | 0.636 ± 0.016 | 0.719 ± 0.031 | 0.570 ± 0.015 | 2.09 |
| 3 | CatBoost | 0.657 ± 0.021 | 0.842 ± 0.012 | 0.629 ± 0.020 | 0.726 ± 0.035 | 0.555 ± 0.016 | 1.57 |
| 4 | XGBoost | 0.653 ± 0.021 | 0.838 ± 0.013 | 0.622 ± 0.020 | 0.711 ± 0.039 | 0.552 ± 0.008 | 0.64 |
| 5 | ExtraTrees | 0.650 ± 0.025 | 0.839 ± 0.010 | 0.625 ± 0.016 | 0.715 ± 0.028 | 0.556 ± 0.017 | 1.85 |
| 6 | HistGradientBoosting | 0.643 ± 0.021 | 0.834 ± 0.014 | 0.619 ± 0.017 | 0.722 ± 0.029 | 0.542 ± 0.014 | 2.21 |
| 7 | LightGBM | 0.642 ± 0.021 | 0.834 ± 0.014 | 0.609 ± 0.026 | 0.681 ± 0.041 | 0.552 ± 0.017 | 0.54 |
| 8 | DecisionTree | 0.606 ± 0.032 | 0.821 ± 0.017 | 0.604 ± 0.017 | 0.773 ± 0.027 | 0.496 ± 0.017 | 0.07 |
| 9 | Dummy | 0.265 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.06 |

## 4. Class-imbalance strategies

| model | strategy | average_precision_mean | f1_mean | recall_mean | precision_mean |
|---|---|---|---|---|---|
| LogisticRegression | none | 0.6679 | 0.5951 | 0.5362 | 0.6697 |
| LogisticRegression | class_weight | 0.6669 | 0.6234 | 0.7895 | 0.5155 |
| LogisticRegression | undersample | 0.6630 | 0.6189 | 0.7842 | 0.5118 |
| LogisticRegression | smote | 0.6630 | 0.6232 | 0.7797 | 0.5199 |
| RandomForest | none | 0.6665 | 0.5748 | 0.5067 | 0.6670 |
| RandomForest | class_weight | 0.6637 | 0.6355 | 0.7190 | 0.5699 |
| RandomForest | undersample | 0.6638 | 0.6284 | 0.7904 | 0.5221 |
| RandomForest | smote | 0.6531 | 0.6263 | 0.6316 | 0.6223 |
| CatBoost | none | 0.6520 | 0.5813 | 0.5201 | 0.6605 |
| CatBoost | class_weight | 0.6572 | 0.6291 | 0.7262 | 0.5554 |
| CatBoost | undersample | 0.6542 | 0.6138 | 0.7672 | 0.5118 |
| CatBoost | smote | 0.6508 | 0.5887 | 0.5531 | 0.6296 |
| XGBoost | none | 0.6514 | 0.5832 | 0.5308 | 0.6486 |
| XGBoost | class_weight | 0.6528 | 0.6215 | 0.7110 | 0.5524 |
| XGBoost | undersample | 0.6385 | 0.6133 | 0.7717 | 0.5091 |
| XGBoost | smote | 0.6517 | 0.5880 | 0.5424 | 0.6441 |

Chosen per model (simplest strategy within the AP tolerance): `CatBoost` -> `class_weight`, `LogisticRegression` -> `none`, `RandomForest` -> `none`, `XGBoost` -> `none`

## 5. Hyper-parameter optimization (Optuna, objective = CV average precision)

| model | strategy | optuna_cv_ap | validation_ap | validation_roc_auc | n_trials | n_pruned | final_fit_s |
|---|---|---|---|---|---|---|---|
| LogisticRegression | none | 0.6695 | 0.6880 | 0.8625 | 50 | 35 | 0.0800 |
| CatBoost | class_weight | 0.6668 | 0.6816 | 0.8607 | 50 | 41 | 0.1900 |
| XGBoost | none | 0.6676 | 0.6758 | 0.8585 | 50 | 35 | 0.2000 |
| RandomForest | none | 0.6700 | 0.6737 | 0.8576 | 50 | 40 | 1.7200 |

**Selected model: `LogisticRegression`** - highest validation average precision among the tuned candidates. Gap to runner-up `CatBoost`: +0.0064 AP (95% bootstrap CI -0.0056 to +0.0188) - the interval includes zero, so the two models are **statistically indistinguishable** on this data.

```json
{
  "C": 0.06382120733298846
}
```

## 6. Threshold selection (validation data only)

| rule | threshold | precision | recall | f1 | flagged_share | expected_cost |
|---|---|---|---|---|---|---|
| default | 0.5000 | 0.7038 | 0.5401 | 0.6112 | 0.2037 | 945.0000 |
| best_f1 | 0.3800 | 0.6124 | 0.7139 | 0.6593 | 0.3094 | 704.0000 |
| business | 0.1900 | 0.4688 | 0.9037 | 0.6174 | 0.5117 | 563.0000 |

Selected rule: `best_f1` -> threshold **0.38**.

## 7. Final held-out test performance

| rule | selected | threshold | precision | recall | f1 | accuracy | roc_auc | pr_auc | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | False | 0.5000 | 0.6562 | 0.5053 | 0.5710 | 0.7984 | 0.8355 | 0.6495 | 189 | 99 | 185 | 936 |
| best_f1 | True | 0.3800 | 0.5541 | 0.6578 | 0.6015 | 0.7686 | 0.8355 | 0.6495 | 246 | 198 | 128 | 837 |
| business | False | 0.1900 | 0.4606 | 0.8743 | 0.6033 | 0.6948 | 0.8355 | 0.6495 | 327 | 383 | 47 | 652 |

At the selected threshold (0.38): TP=246, TN=837, FP=198, FN=128; precision 0.554, recall 0.658, F1 0.601, ROC-AUC 0.836, PR-AUC 0.650, accuracy 0.769.

## 8. Probability calibration

Test Brier score 0.139, ECE 0.032 (validation ECE 0.024).

Expected calibration error 0.032 is within the configured tolerance (0.05), so no major miscalibration was detected on this test set. ECE from 10 bins on ~1,400 customers is itself noisy: inspect `calibration_curve_test.png` before treating outputs as literal probabilities, and re-check on new data.

## 9. Explainability

Explainer `LinearExplainer` (log-odds scale) on 1000 test customers. Most influential features: `tenure`, `contract_length_months`, `charge_per_tenure_month`, `is_month_to_month`, `InternetService_Fiber optic`. See `artifacts/reports/shap_summary.md`. SHAP shows model associations, not causation.

## 10. Limitations

- One public benchmark dataset; results do not guarantee performance on another company's customers.
- Differences between top models are often within one CV standard deviation; treat the ranking as indicative.
- Class-weighted models produce inflated probabilities; use the risk bands for ranking, not as literal probabilities unless calibration is verified.
- SHAP shows associations inside the model, not causes of churn.

## 11. Stage timings (seconds)

| stage | seconds |
|---|---|
| 1. data validation | 0.2 |
| 2. exploratory data analysis | 5.1 |
| 3. stratified split | 0.1 |
| 4. feature-set comparison | 5.8 |
| 5. model benchmark | 53.2 |
| 6. class-imbalance study | 109.6 |
| 7. hyper-parameter optimization | 387.8 |
| 8. model selection and threshold | 2.8 |
| 9. final test evaluation | 0.9 |
| 10. learning curve | 3.1 |
| 11. SHAP explainability | 4.5 |
