"""Preprocessing, column detection, feature engineering and leakage safeguards."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from src.data import prepare_dataset, stratified_split
from src.feature_engineering import FEATURE_DOCS, ChurnFeatureEngineer
from src.preprocessing import build_model_pipeline, build_preprocessing_pipeline, detect_columns, detect_columns_after_features


@pytest.fixture()
def split(raw_df, cfg):
    prepared = prepare_dataset(raw_df, cfg)
    return stratified_split(prepared.X, prepared.y, cfg)


def test_detect_columns_handles_string_object_category_bool():
    df = pd.DataFrame({"a": [1, 2], "b": [1.5, 2.5], "c": ["x", "y"], "d": pd.Categorical(["u", "v"]),
                       "e": [True, False], "f": pd.Series(["p", "q"], dtype="object")})
    numeric, categorical = detect_columns(df)
    assert numeric == ["a", "b"] and categorical == ["c", "d", "e", "f"]


def test_feature_engineering_creates_documented_features_without_target(split):
    fe = ChurnFeatureEngineer(add_features=True).fit(split.X_train)
    out = fe.transform(split.X_train)
    assert set(FEATURE_DOCS) <= set(out.columns)
    assert "Churn" not in out.columns and "customerID" not in out.columns
    assert out["tenure_group"].dropna().isin(["0-12m", "13-24m", "25-48m", "49m+"]).all()
    assert out["service_count"].between(0, 9).all()
    assert out["protection_service_count"].between(0, 4).all()
    assert np.isfinite(out[["avg_monthly_spend", "charge_per_tenure_month", "charges_per_service"]]).all().all()
    assert out["monthly_vs_avg_ratio"].replace([np.inf, -np.inf], np.nan).dropna().gt(0).all()
    assert set(out["is_month_to_month"].unique()) <= {0, 1}


def test_feature_engineering_values_on_a_known_row():
    row = pd.DataFrame([{
        "tenure": 10, "MonthlyCharges": 50.0, "TotalCharges": "400", "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check", "Partner": "No", "Dependents": "Yes"}])
    out = ChurnFeatureEngineer().fit(row).transform(row).iloc[0]
    assert out["avg_monthly_spend"] == pytest.approx(40.0)
    assert out["monthly_vs_avg_ratio"] == pytest.approx(1.25)
    assert out["service_count"] == 4          # phone + internet + backup + streaming TV
    assert out["tenure_group"] == "0-12m"
    assert out["fiber_no_support"] == 1 and out["is_electronic_check"] == 1 and out["has_family"] == 1
    assert out["contract_length_months"] == 1 and out["is_auto_payment"] == 0


def test_feature_engineering_is_stateless_and_row_independent(split):
    fe = ChurnFeatureEngineer().fit(split.X_train)
    whole = fe.transform(split.X_test)
    single = fe.transform(split.X_test.iloc[[3]])
    pd.testing.assert_series_equal(whole.iloc[3], single.iloc[0], check_names=False)


def test_feature_engineering_reports_missing_columns(split):
    with pytest.raises(ValueError, match="Missing columns"):
        ChurnFeatureEngineer().fit(split.X_train.drop(columns=["Contract"]))


@pytest.mark.parametrize("engineered", [False, True])
def test_pipeline_fits_on_train_only_and_handles_unseen_categories(split, engineered):
    numeric, categorical = detect_columns_after_features(split.X_train, engineered)
    pipe = build_model_pipeline(numeric, categorical, LogisticRegression(max_iter=500), engineered, scale=True)
    pipe.fit(split.X_train, split.y_train)
    unseen = split.X_valid.head(5).copy()
    unseen["Contract"] = "Five year"
    unseen["PaymentMethod"] = "Crypto"
    proba = pipe.predict_proba(unseen)[:, 1]
    assert proba.shape == (5,) and np.isfinite(proba).all()


def test_imputer_statistics_come_from_training_data_only(split):
    numeric, categorical = detect_columns_after_features(split.X_train, True)
    prep = build_preprocessing_pipeline(numeric, categorical, True, scale=False)
    train = split.X_train.copy()
    train.loc[train.index[:5], "MonthlyCharges"] = np.nan
    test_like = split.X_valid.copy()
    test_like["MonthlyCharges"] = test_like["MonthlyCharges"] * 100    # would shift a median if leaked
    prep.fit(train)
    median_fitted = prep.named_steps["preprocess"].named_transformers_["numeric"].named_steps["imputer"].statistics_
    names = prep.named_steps["preprocess"].transformers_[0][2]
    train_median = ChurnFeatureEngineer().fit(train).transform(train)["MonthlyCharges"].median()
    assert median_fitted[names.index("MonthlyCharges")] == pytest.approx(train_median)
    prep.transform(test_like)                                       # transform must not refit
    again = prep.named_steps["preprocess"].named_transformers_["numeric"].named_steps["imputer"].statistics_
    assert np.allclose(median_fitted, again)


def test_missing_values_are_imputed(split):
    numeric, categorical = detect_columns_after_features(split.X_train, True)
    pipe = build_model_pipeline(numeric, categorical, LogisticRegression(max_iter=500), True, scale=True)
    pipe.fit(split.X_train, split.y_train)
    holes = split.X_valid.head(10).copy()
    holes.loc[holes.index[0], "Contract"] = np.nan
    holes.loc[holes.index[1], "tenure"] = np.nan
    assert np.isfinite(pipe.predict_proba(holes)).all()


def test_pipeline_is_clonable_and_unfitted_clone_has_no_state(split):
    numeric, categorical = detect_columns_after_features(split.X_train, True)
    pipe = build_model_pipeline(numeric, categorical, LogisticRegression(max_iter=500), True, scale=True)
    pipe.fit(split.X_train, split.y_train)
    assert not hasattr(clone(pipe).named_steps["model"], "coef_")
