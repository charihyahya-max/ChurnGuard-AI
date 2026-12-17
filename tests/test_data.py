"""Dataset loading, validation, target encoding and splitting."""

import pandas as pd
import pytest

from src.data import coerce_types, encode_target, prepare_dataset, read_csv, stratified_split
from src.validation import (
    DataValidationError,
    InputValidationError,
    validate_dataset,
    validate_prediction_input,
)


def test_read_csv_missing_file_gives_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        read_csv(tmp_path / "nope.csv")


def test_coerce_types_handles_blank_total_charges_and_tenure_zero(raw_df, cfg):
    cleaned = coerce_types(raw_df, cfg["data"]["numeric_columns"])
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"].eq(0.0).all()
    assert not cleaned["TotalCharges"].isna().any()


def test_encode_target_maps_yes_no_and_rejects_unknown():
    assert encode_target(pd.Series(["Yes", " no ", "YES"]), "Yes", "No").tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="Unexpected"):
        encode_target(pd.Series(["Yes", "Maybe"]), "Yes", "No")


def test_prepare_dataset_drops_id_and_target_and_exact_duplicates(raw_df, cfg):
    dup = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)
    prepared = prepare_dataset(dup, cfg)
    assert "customerID" not in prepared.X.columns and "Churn" not in prepared.X.columns
    assert prepared.dropped_duplicates == 1
    assert len(prepared.X) == len(raw_df)
    assert set(prepared.y.unique()) <= {0, 1}
    assert prepared.ids is not None and len(prepared.ids) == len(prepared.X)


def test_stratified_split_sizes_stratification_and_no_overlap(raw_df, cfg):
    prepared = prepare_dataset(raw_df, cfg)
    split = stratified_split(prepared.X, prepared.y, cfg)
    n = len(prepared.X)
    assert abs(len(split.X_train) - 0.6 * n) <= 2
    assert abs(len(split.X_valid) - 0.2 * n) <= 2
    assert abs(len(split.X_test) - 0.2 * n) <= 2
    idx = [set(split.X_train.index), set(split.X_valid.index), set(split.X_test.index)]
    assert not (idx[0] & idx[1] or idx[0] & idx[2] or idx[1] & idx[2])
    assert len(idx[0] | idx[1] | idx[2]) == n
    for y in (split.y_train, split.y_valid, split.y_test):
        assert abs(y.mean() - prepared.y.mean()) < 0.03


def test_split_is_reproducible(raw_df, cfg):
    prepared = prepare_dataset(raw_df, cfg)
    a = stratified_split(prepared.X, prepared.y, cfg)
    b = stratified_split(prepared.X, prepared.y, cfg)
    assert a.X_test.index.equals(b.X_test.index)


def test_validate_dataset_passes_on_good_data_and_reports_blank_total_charges(raw_df, cfg):
    report = validate_dataset(raw_df, cfg)
    assert report.ok
    assert "TotalCharges" in report.info["dtype_issues"]
    assert report.info["missing_values"]["TotalCharges"] > 0
    assert "Data Quality Report" in report.to_markdown()


def test_validate_dataset_flags_blocking_problems(raw_df, cfg):
    with pytest.raises(DataValidationError, match="Target column"):
        validate_dataset(raw_df.drop(columns=["Churn"]), cfg).raise_if_invalid()
    with pytest.raises(DataValidationError, match="Required feature columns"):
        validate_dataset(raw_df.drop(columns=["Contract"]), cfg).raise_if_invalid()
    bad_target = raw_df.copy()
    bad_target.loc[0, "Churn"] = "Maybe"
    with pytest.raises(DataValidationError, match="unexpected values"):
        validate_dataset(bad_target, cfg).raise_if_invalid()
    assert not validate_dataset(raw_df.iloc[0:0], cfg).ok


def test_validate_dataset_detects_duplicates_and_outliers(raw_df, cfg):
    dup = pd.concat([raw_df, raw_df.iloc[:5]], ignore_index=True)
    report = validate_dataset(dup, cfg)
    assert report.info["duplicate_rows"] == 5
    spiked = raw_df.copy()
    spiked.loc[0, "MonthlyCharges"] = 10_000.0
    assert validate_dataset(spiked, cfg).info["outliers"]["MonthlyCharges"]["count"] >= 1


def test_validate_prediction_input_errors_and_warnings(raw_df):
    cols = [c for c in raw_df.columns if c not in ("customerID", "Churn")]
    levels = {"Contract": ["Month-to-month", "One year", "Two year"]}
    with pytest.raises(InputValidationError, match="missing required columns"):
        validate_prediction_input(raw_df.drop(columns=["tenure"]), cols, ["tenure"], levels)
    with pytest.raises(InputValidationError, match="no rows"):
        validate_prediction_input(raw_df.iloc[0:0], cols, ["tenure"], levels)
    odd = raw_df.head(3).copy()
    odd.loc[odd.index[0], "Contract"] = "Five year"
    warnings = validate_prediction_input(odd, cols, ["tenure"], levels)
    assert any("Five year" in w for w in warnings)
