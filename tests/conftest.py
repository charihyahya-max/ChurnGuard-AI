"""Shared fixtures: a synthetic Telco-schema dataset (tests never need the real CSV)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config

SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def make_synthetic_telco(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Generate a small dataset with the IBM Telco schema and a learnable churn signal."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n)
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.2])
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n)
    monthly = np.round(rng.uniform(20, 115, n), 2)
    df = pd.DataFrame({
        "customerID": [f"{i:04d}-TEST" for i in range(n)],
        "gender": rng.choice(["Female", "Male"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": tenure,
        "PhoneService": rng.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": internet,
    })
    for service in SERVICES:
        df[service] = np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n))
    df["Contract"] = contract
    df["PaperlessBilling"] = rng.choice(["Yes", "No"], n)
    df["PaymentMethod"] = payment
    df["MonthlyCharges"] = monthly
    df["TotalCharges"] = np.round(monthly * tenure, 2).astype(str)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "          # blank strings as in the real file
    logit = (-1.0 + 1.3 * (contract == "Month-to-month") - 0.04 * tenure + 0.8 * (internet == "Fiber optic")
             + 0.5 * (payment == "Electronic check") + 0.01 * (monthly - 65))
    df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return df


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return make_synthetic_telco(600, seed=1)


@pytest.fixture()
def cfg() -> dict:
    """Tiny, fast configuration for end-to-end tests."""
    return load_config(mode="fast", overrides={
        "cv": {"n_splits": 3},
        "models": ["Dummy", "LogisticRegression", "DecisionTree", "LightGBM"],
        "runtime": {"n_estimators": 20},
        "optimization": {"top_k": 2, "n_trials": 3, "cv_splits": 2, "early_stopping_rounds": 5},
        "explainability": {"sample_size": 40, "background_size": 30, "top_n": 8},
        "learning_curve": {"enabled": True, "cv_splits": 2, "train_sizes": [0.5, 1.0]},
        "feature_engineering": {"reference_models": ["LogisticRegression"]},
        "data": {"expected_rows": 600},
    })


@pytest.fixture(scope="session")
def csv_path(tmp_path_factory, raw_df) -> str:
    path = tmp_path_factory.mktemp("data") / "telco.csv"
    raw_df.to_csv(path, index=False)
    return str(path)


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory, csv_path):
    """Run the whole pipeline once on synthetic data; shared by training/prediction tests."""
    from src.config import load_config
    from src.train import run_pipeline

    out = tmp_path_factory.mktemp("artifacts")
    cfg = load_config(mode="fast", overrides={
        "cv": {"n_splits": 3},
        "models": ["Dummy", "LogisticRegression", "DecisionTree", "LightGBM"],
        "runtime": {"n_estimators": 20},
        "optimization": {"top_k": 2, "n_trials": 3, "cv_splits": 2, "early_stopping_rounds": 5},
        "explainability": {"sample_size": 40, "background_size": 30, "top_n": 8},
        "learning_curve": {"enabled": True, "cv_splits": 2, "train_sizes": [0.5, 1.0]},
        "feature_engineering": {"reference_models": ["LogisticRegression"]},
        "data": {"expected_rows": 600},
        "paths": {"processed_dir": str(out / "processed")},
    })
    results = run_pipeline(cfg, csv_path, output_dir=out, skip_eda=False)
    return {"results": results, "out": out, "cfg": cfg, "csv": csv_path}
