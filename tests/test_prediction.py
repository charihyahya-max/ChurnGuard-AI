"""Prediction CLI/API: output contract, consistency with training, input validation."""

import numpy as np
import pandas as pd
import pytest

from src.predict import ModelNotFoundError, load_artifacts, predict_frame
from src.predict import main as predict_main
from src.validation import InputValidationError


@pytest.fixture(scope="module")
def artifacts(trained_run):
    return load_artifacts(trained_run["out"] / "models")


@pytest.fixture()
def customers(trained_run):
    return pd.read_csv(trained_run["out"] / "processed/test.csv").drop(columns=["Churn"]).head(12)


def test_output_contract(artifacts, customers):
    pipeline, meta = artifacts
    out = predict_frame(customers, pipeline, meta)
    assert list(out.columns) == ["customerID", "churn_probability", "predicted_churn", "risk_category", "threshold"]
    assert out["customerID"].tolist() == customers["customerID"].tolist()
    assert out["churn_probability"].between(0, 1).all()
    assert set(out["risk_category"]) <= {"Low", "Medium", "High"}
    thr = meta["threshold"]["threshold"]
    assert (out["threshold"] == thr).all()
    assert (out["predicted_churn"] == (out["churn_probability"] >= thr).astype(int)).all()
    assert (out.loc[out["risk_category"] == "High", "predicted_churn"] == 1).all()


def test_prediction_matches_training_time_probabilities(trained_run, artifacts):
    pipeline, meta = artifacts
    test = pd.read_csv(trained_run["out"] / "processed/test.csv").drop(columns=["Churn"])
    saved = pd.read_csv(trained_run["out"] / "metrics/test_predictions.csv")
    out = predict_frame(test, pipeline, meta)
    np.testing.assert_allclose(out["churn_probability"], saved["churn_probability"], atol=1e-5)


def test_prediction_does_not_modify_model_or_input(artifacts, customers):
    pipeline, meta = artifacts
    before = customers.copy(deep=True)
    coef_before = repr(pipeline.named_steps["model"].get_params())
    predict_frame(customers, pipeline, meta)
    pd.testing.assert_frame_equal(before, customers)
    assert repr(pipeline.named_steps["model"].get_params()) == coef_before


def test_row_order_and_batch_size_do_not_change_scores(artifacts, customers):
    pipeline, meta = artifacts
    full = predict_frame(customers, pipeline, meta)
    single = predict_frame(customers.iloc[[5]], pipeline, meta)
    shuffled = predict_frame(customers.iloc[::-1], pipeline, meta)
    assert single["churn_probability"].iloc[0] == pytest.approx(full["churn_probability"].iloc[5], abs=1e-9)
    np.testing.assert_allclose(shuffled["churn_probability"].to_numpy()[::-1], full["churn_probability"].to_numpy())


def test_without_identifier_uses_row_number(artifacts, customers):
    pipeline, meta = artifacts
    out = predict_frame(customers.drop(columns=["customerID"]), pipeline, meta)
    assert out.columns[0] == "row_number" and out["row_number"].tolist() == list(range(len(customers)))


def test_extra_columns_and_target_column_are_ignored(artifacts, customers):
    pipeline, meta = artifacts
    noisy = customers.assign(Churn="Yes", surprise=1)
    np.testing.assert_allclose(predict_frame(noisy, pipeline, meta)["churn_probability"],
                               predict_frame(customers, pipeline, meta)["churn_probability"])


def test_unknown_categories_and_missing_values_are_scored(artifacts, customers, caplog):
    pipeline, meta = artifacts
    odd = customers.copy()
    odd.loc[odd.index[0], "Contract"] = "Five year"
    odd["TotalCharges"] = odd["TotalCharges"].astype(object)
    odd.loc[odd.index[1], "TotalCharges"] = " "
    odd.loc[odd.index[2], "InternetService"] = np.nan
    with caplog.at_level("WARNING"):
        out = predict_frame(odd, pipeline, meta)
    assert np.isfinite(out["churn_probability"]).all()
    assert "Five year" in caplog.text


def test_missing_required_columns_raise_clear_error(artifacts, customers):
    pipeline, meta = artifacts
    with pytest.raises(InputValidationError, match="Contract"):
        predict_frame(customers.drop(columns=["Contract"]), pipeline, meta)
    with pytest.raises(InputValidationError, match="no rows"):
        predict_frame(customers.iloc[0:0], pipeline, meta)
    with pytest.raises(InputValidationError, match="threshold"):
        predict_frame(customers, pipeline, meta, threshold=1.5)


def test_threshold_override_changes_classes_only(artifacts, customers):
    pipeline, meta = artifacts
    base, strict = predict_frame(customers, pipeline, meta), predict_frame(customers, pipeline, meta, threshold=0.99)
    np.testing.assert_allclose(base["churn_probability"], strict["churn_probability"])
    assert strict["predicted_churn"].sum() <= base["predicted_churn"].sum() and (strict["threshold"] == 0.99).all()


def test_cli_writes_csv_and_returns_exit_codes(trained_run, customers, tmp_path, capsys):
    model_dir = str(trained_run["out"] / "models")
    inp, out = tmp_path / "in.csv", tmp_path / "pred" / "out.csv"
    customers.to_csv(inp, index=False)
    assert predict_main(["--input", str(inp), "--output", str(out), "--model-dir", model_dir]) == 0
    assert len(pd.read_csv(out)) == len(customers)
    assert predict_main(["--input", str(inp), "--model-dir", model_dir]) == 0
    assert "churn_probability" in capsys.readouterr().out

    customers.drop(columns=["tenure"]).to_csv(inp, index=False)
    assert predict_main(["--input", str(inp), "--model-dir", model_dir]) == 3
    assert "missing required columns" in capsys.readouterr().err
    assert predict_main(["--input", str(tmp_path / "none.csv"), "--model-dir", model_dir]) == 2


def test_missing_model_directory_gives_actionable_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="src.train"):
        load_artifacts(tmp_path)
