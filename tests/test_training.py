"""End-to-end pipeline on synthetic data: artifacts, leakage guards, reproducibility."""


import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    calibration_summary,
    classification_metrics,
    compare_thresholds,
    paired_bootstrap_ap_difference,
    risk_category,
)
from src.train import main as train_main
from src.utils import load_json


def test_pipeline_creates_all_artifacts(trained_run):
    out = trained_run["out"]
    expected = [
        "models/best_pipeline.joblib", "models/preprocessing_pipeline.joblib", "models/threshold.json",
        "models/model_metadata.json", "models/feature_names.json", "models/training_config.json",
        "metrics/model_comparison.csv", "metrics/feature_set_comparison.csv", "metrics/imbalance_comparison.csv",
        "metrics/optuna_best_params.json", "metrics/threshold_grid_validation.csv",
        "metrics/threshold_comparison_validation.csv", "metrics/final_metrics.json", "metrics/final_metrics.csv",
        "metrics/calibration_bins_test.csv", "metrics/learning_curve.csv", "metrics/shap_global_importance.csv",
        "metrics/shap_local_explanations.csv", "reports/data_quality_report.md", "reports/final_report.md",
        "reports/classification_report_test.txt", "reports/shap_summary.md", "reports/run_summary.json",
        "figures/confusion_matrix_test.png", "figures/roc_curve_test.png", "figures/precision_recall_curve_test.png",
        "figures/calibration_curve_test.png", "figures/learning_curve.png", "figures/f1_comparison.png",
        "figures/shap_beeswarm.png", "figures/shap_global_importance.png", "figures/shap_summary.png",
        "figures/shap_waterfall_highest_risk.png", "figures/model_comparison_metrics.png",
        "figures/eda_churn_distribution.png", "figures/eda_numerical_distributions.png",
        "figures/eda_categorical_churn_rates.png", "figures/eda_correlation_heatmap.png",
        "figures/eda_tenure_analysis.png", "figures/eda_monthly_charges_analysis.png",
        "figures/eda_contract_analysis.png",
    ]
    missing = [p for p in expected if not (out / p).exists() or (out / p).stat().st_size == 0]
    assert not missing, missing


def test_final_metrics_are_consistent_and_not_hardcoded(trained_run):
    out = trained_run["out"]
    metrics = load_json(out / "metrics/final_metrics.json")["test"]
    preds = pd.read_csv(out / "metrics/test_predictions.csv")
    threshold = load_json(out / "models/threshold.json")["threshold"]
    recomputed = classification_metrics(preds["y_true"], preds["churn_probability"], threshold)
    for key in ("precision", "recall", "f1", "true_positives", "false_positives", "false_negatives", "true_negatives"):
        assert recomputed[key] == pytest.approx(metrics[key], abs=1e-4)
    total = sum(metrics[k] for k in ("true_positives", "false_positives", "false_negatives", "true_negatives"))
    assert total == metrics["n"] == len(preds)


def test_test_split_never_used_for_selection(trained_run, monkeypatch):
    """Selection inputs (benchmark/candidates/thresholds) must not change if test labels are scrambled."""
    import src.train as train_module
    from src.train import run_pipeline

    cfg, csv, out = trained_run["cfg"], trained_run["csv"], trained_run["out"]
    original = train_module.stratified_split

    def scrambled(X, y, config):
        split = original(X, y, config)
        rng = np.random.default_rng(0)
        split.y_test = pd.Series(rng.permutation(split.y_test.to_numpy()), index=split.y_test.index)
        return split

    monkeypatch.setattr(train_module, "stratified_split", scrambled)
    other = out.parent / "scrambled_run"
    results = run_pipeline(cfg, csv, output_dir=other, skip_eda=True, skip_shap=True)
    ref = trained_run["results"]
    assert results["best_model"] == ref["best_model"]
    assert results["threshold"] == ref["threshold"]
    pd.testing.assert_frame_equal(results["benchmark"].drop(columns=[c for c in results["benchmark"] if "fit_time" in c]),
                                  ref["benchmark"].drop(columns=[c for c in ref["benchmark"] if "fit_time" in c]))
    assert results["test_metrics"]["roc_auc"] != ref["test_metrics"]["roc_auc"]   # only the test numbers move


def test_threshold_selected_from_validation_only():
    rng = np.random.default_rng(0)
    y_val = rng.integers(0, 2, 400)
    p_val = np.clip(0.35 * y_val + rng.normal(0.3, 0.15, 400), 0, 1)
    cfg = {"threshold": {"grid_min": 0.05, "grid_max": 0.95, "grid_step": 0.01, "strategy": "f1",
                         "cost_false_negative": 5.0, "cost_false_positive": 1.0}}
    result = compare_thresholds(y_val, p_val, cfg)
    assert set(result["candidates"]) == {"default", "best_f1", "business"}
    table = result["table"]
    assert result["candidates"]["best_f1"] == table.loc[table["f1"].idxmax(), "threshold"] or \
        table.loc[table["threshold"] == result["candidates"]["best_f1"], "f1"].iloc[0] == pytest.approx(table["f1"].max())
    assert result["candidates"]["business"] <= result["candidates"]["default"]      # 5:1 costs favour flagging more
    assert result["selected_threshold"] == result["candidates"]["best_f1"]


def test_risk_category_and_calibration_helpers():
    assert risk_category([0.05, 0.25, 0.6], 0.4, 0.6).tolist() == ["Low", "Medium", "High"]
    cal = calibration_summary([0, 0, 1, 1], [0.0, 0.1, 0.9, 1.0], 5)
    assert 0 <= cal["ece"] < 0.2 and cal["brier_score"] < 0.05
    perfect = calibration_summary(np.r_[np.zeros(500), np.ones(500)], np.r_[np.zeros(500), np.ones(500)], 10)
    assert perfect["ece"] == pytest.approx(0.0)
    diff = paired_bootstrap_ap_difference([0, 1] * 50, np.linspace(0, 1, 100), np.linspace(0, 1, 100), n_boot=50)
    assert diff["difference"] == 0 and not diff["significant"]


def test_pipeline_is_reproducible(trained_run, cfg):
    """Same seed + data => identical selection, threshold and test confusion matrix."""
    from src.train import run_pipeline
    second = run_pipeline(trained_run["cfg"], trained_run["csv"], output_dir=trained_run["out"].parent / "repeat",
                          skip_eda=True, skip_shap=True)
    first = trained_run["results"]
    assert second["best_model"] == first["best_model"] and second["threshold"] == first["threshold"]
    for key in ("true_positives", "false_positives", "false_negatives", "true_negatives"):
        assert second["test_metrics"][key] == first["test_metrics"][key]


def test_serialization_roundtrip_preserves_predictions(trained_run):
    out = trained_run["out"]
    pipeline = joblib.load(out / "models/best_pipeline.joblib")
    preprocessing = joblib.load(out / "models/preprocessing_pipeline.joblib")
    X = pd.read_csv(out / "processed/test.csv").drop(columns=["customerID", "Churn"])
    saved = pd.read_csv(out / "metrics/test_predictions.csv")
    np.testing.assert_allclose(pipeline.predict_proba(X)[:, 1], saved["churn_probability"], atol=1e-6)
    names = load_json(out / "models/feature_names.json")["model_input_features"]
    assert preprocessing.transform(X).shape[1] == len(names)


def test_metadata_documents_provenance(trained_run):
    meta = load_json(trained_run["out"] / "models/model_metadata.json")
    assert meta["dataset"]["rows_used"] == 600 and len(meta["dataset"]["sha256"]) == 64
    assert meta["input_columns"] and "customerID" not in meta["input_columns"]
    assert "scikit-learn" in meta["library_versions"] and meta["random_state"] == 42
    assert meta["categorical_levels"]["Contract"]


def test_cli_missing_dataset_returns_error_code(tmp_path, capsys):
    code = train_main(["--data", str(tmp_path / "missing.csv"), "--output", str(tmp_path / "a")])
    assert code == 2 and "Dataset not found" in capsys.readouterr().err


def test_cli_invalid_dataset_is_rejected_before_training(tmp_path, raw_df, capsys):
    bad = tmp_path / "bad.csv"
    raw_df.drop(columns=["Churn"]).to_csv(bad, index=False)
    code = train_main(["--data", str(bad), "--output", str(tmp_path / "a")])
    assert code == 3 and "validation failed" in capsys.readouterr().err
    assert not (tmp_path / "a/models/best_pipeline.joblib").exists()


def test_config_modes_and_validation():
    from src.config import load_config
    fast, full = load_config(mode="fast"), load_config(mode="full")
    assert fast["optimization"]["n_trials"] < full["optimization"]["n_trials"]
    assert fast["runtime"]["n_jobs"] == 1 and fast["split"]["train_size"] == 0.6
    with pytest.raises(ValueError):
        load_config(mode="turbo")
    with pytest.raises(ValueError, match="sum to 1"):
        load_config(overrides={"split": {"train_size": 0.9}})
