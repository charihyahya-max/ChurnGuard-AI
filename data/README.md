# Data

The dataset is **not** stored in this repository.

## Required file

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

IBM Telco Customer Churn sample dataset (7,043 customers, 21 columns). Sources:

- Kaggle: <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
- IBM sample-data repository: <https://github.com/IBM/telco-customer-churn-on-icp4d>

Check the licence/terms of the source you download from before redistributing. `.gitignore` excludes
everything in `data/raw/` and `data/processed/` (and all `*.csv`) so the file cannot be committed by accident.
The IBM repository's copy is named `Telco-Customer-Churn.csv`; rename it to the expected name or pass `--data`.

## Schema

| Column | Type | Notes |
|---|---|---|
| `customerID` | identifier | removed before modelling; echoed back by `src.predict` |
| `gender`, `SeniorCitizen`, `Partner`, `Dependents` | demographic | see *Ethical considerations* in `MODEL_CARD.md` |
| `tenure` | numeric | months with the company |
| `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | categorical | subscribed services |
| `Contract`, `PaperlessBilling`, `PaymentMethod` | categorical | account information |
| `MonthlyCharges`, `TotalCharges` | numeric | `TotalCharges` is stored as text; 11 blanks belong to `tenure == 0` customers |
| `Churn` | target | `Yes` -> 1, `No` -> 0 |

## Known data quirks (handled automatically)

- `TotalCharges` contains blank strings for customers with `tenure == 0`. They are set to 0 by a deterministic
  business rule (nothing has been billed yet); any other missing value is imputed with training-set statistics.
- The positive class is about 26.5 % of customers (imbalanced, not extreme).

## Generated folders

- `data/processed/` - `train.csv`, `valid.csv`, `test.csv` written by the pipeline for traceability (git-ignored).

## Scoring new customers

`python -m src.predict --input <csv>` expects the same columns as the raw file (the target column is optional and
ignored; `customerID` is optional and returned if present).
