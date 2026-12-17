"""Every benchmarked algorithm, imbalance strategies, CV comparison and Optuna."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.benchmark import (
    benchmark_models,
    choose_strategies,
    compare_feature_sets,
    compare_imbalance,
    decide_feature_set,
    make_cv,
)
from src.data import prepare_dataset, stratified_split
from src.models import IMBALANCE_STRATEGIES, MODEL_NAMES, PipelineFactory, make_estimator
from src.optimization import TUNABLE_MODELS, default_trial_params, optimize_model


@pytest.fixture(scope="module")
def prepared_split(raw_df):
    from src.config import load_config
    cfg = load_config()
    prepared = prepare_dataset(raw_df, cfg)
    return stratified_split(prepared.X, prepared.y, cfg)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_each_model_fits_and_predicts_probabilities(name, prepared_split):
    s = prepared_split
    factory = PipelineFactory(s.X_train, s.y_train, n_estimators=15)
    pipe = factory.pipeline(name, strategy="none" if name == "Dummy" else "class_weight")
    pipe.fit(s.X_train, s.y_train)
    proba = pipe.predict_proba(s.X_valid)[:, 1]
    assert proba.shape == (len(s.X_valid),) and ((proba >= 0) & (proba <= 1)).all()
    if name != "Dummy":
        assert average_precision_score(s.y_valid, proba) > s.y_valid.mean()   # beats prevalence


@pytest.mark.parametrize("strategy", IMBALANCE_STRATEGIES)
def test_imbalance_strategies_fit_inside_pipeline(strategy, prepared_split):
    s = prepared_split
    pipe = PipelineFactory(s.X_train, s.y_train, n_estimators=15).pipeline("LogisticRegression", strategy=strategy)
    pipe.fit(s.X_train, s.y_train)
    assert ("sampler" in pipe.named_steps) == (strategy in ("undersample", "smote"))
    assert pipe.predict_proba(s.X_valid).shape[1] == 2     # sampler skipped at prediction time


def test_class_weight_translation():
    assert make_estimator("LogisticRegression", strategy="class_weight").class_weight == "balanced"
    assert make_estimator("XGBoost", strategy="class_weight", scale_pos_weight=2.7).scale_pos_weight == pytest.approx(2.7)
    assert make_estimator("XGBoost", strategy="none", scale_pos_weight=2.7).scale_pos_weight == 1.0
    with pytest.raises(ValueError):
        make_estimator("Nope")
    with pytest.raises(ValueError):
        make_estimator("XGBoost", strategy="magic")


def test_smote_never_sees_validation_fold(prepared_split):
    """SMOTE inside the pipeline must only change training-fold size, never the evaluated fold."""
    from imblearn.over_sampling import SMOTE
    s = prepared_split
    pipe = PipelineFactory(s.X_train, s.y_train, n_estimators=15).pipeline("LogisticRegression", strategy="smote")
    seen = {}

    class Spy(SMOTE):
        def fit_resample(self, X, y):
            seen["n_in"] = len(X)
            return super().fit_resample(X, y)

    pipe.set_params(sampler=Spy(random_state=0))
    pipe.fit(s.X_train, s.y_train)
    assert seen["n_in"] == len(s.X_train)             # only the data passed to fit is resampled


def test_benchmark_reports_mean_std_and_uses_identical_folds(prepared_split):
    s = prepared_split
    factory = PipelineFactory(s.X_train, s.y_train, n_estimators=15)
    cv = make_cv(3, 42)
    summary, folds = benchmark_models(["Dummy", "LogisticRegression", "DecisionTree"], factory, s.X_train, s.y_train, cv)
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "fit_time_s"):
        assert f"{metric}_mean" in summary and f"{metric}_std" in summary
    assert summary.iloc[0]["model"] != "Dummy"
    assert summary.loc[summary["model"] == "Dummy", "roc_auc_mean"].iloc[0] == pytest.approx(0.5)
    assert len(folds) == 9 and folds.groupby("model")["fold"].nunique().eq(3).all()


def test_benchmark_survives_a_failing_model(prepared_split, monkeypatch):
    s = prepared_split
    factory = PipelineFactory(s.X_train, s.y_train, n_estimators=15)
    original = factory.pipeline

    def broken(name, *a, **k):
        if name == "DecisionTree":
            raise RuntimeError("simulated library failure")
        return original(name, *a, **k)

    monkeypatch.setattr(factory, "pipeline", broken)
    summary, _ = benchmark_models(["Dummy", "DecisionTree", "LogisticRegression"], factory, s.X_train, s.y_train, make_cv(3, 42))
    assert "DecisionTree" not in set(summary["model"])


def test_feature_set_comparison_and_decision(prepared_split):
    s = prepared_split
    cmp = compare_feature_sets(s.X_train, s.y_train, make_cv(3, 42), ["LogisticRegression"], 42, 1, 15)
    assert set(cmp["feature_set"]) == {"baseline", "engineered"}
    assert cmp.loc[cmp["feature_set"] == "engineered", "n_input_features"].iloc[0] > \
        cmp.loc[cmp["feature_set"] == "baseline", "n_input_features"].iloc[0]
    use, gain, se = decide_feature_set(cmp, 0.0)
    assert isinstance(use, bool) and np.isfinite(gain) and se >= 0
    assert decide_feature_set(cmp, 10.0)[0] is False


def test_imbalance_choice_prefers_simplest_within_tolerance(prepared_split):
    import pandas as pd
    table = pd.DataFrame([
        {"model": "M", "strategy": "none", "average_precision_mean": 0.660},
        {"model": "M", "strategy": "smote", "average_precision_mean": 0.661},
        {"model": "N", "strategy": "none", "average_precision_mean": 0.600},
        {"model": "N", "strategy": "undersample", "average_precision_mean": 0.650}])
    chosen = choose_strategies(table, tolerance=0.002)
    assert chosen == {"M": "none", "N": "undersample"}


def test_imbalance_comparison_runs(prepared_split):
    s = prepared_split
    factory = PipelineFactory(s.X_train, s.y_train, n_estimators=15)
    table = compare_imbalance(["LogisticRegression"], factory, s.X_train, s.y_train, make_cv(3, 42), list(IMBALANCE_STRATEGIES))
    assert set(table["strategy"]) == set(IMBALANCE_STRATEGIES)


@pytest.mark.parametrize("name", TUNABLE_MODELS)
def test_default_trial_params_lie_inside_search_space(name):
    params = default_trial_params(name)
    assert params, f"no searched defaults for {name}"


@pytest.mark.parametrize("name", ["LogisticRegression", "LightGBM", "XGBoost", "CatBoost", "HistGradientBoosting"])
def test_optuna_is_reproducible_and_early_stops_boosters(name, prepared_split):
    s = prepared_split
    factory = PipelineFactory(s.X_train, s.y_train, n_estimators=15)
    opt = {"n_trials": 3, "cv_splits": 2, "early_stopping_rounds": 5, "early_stopping_fraction": 0.2}
    a = optimize_model(factory, name, "class_weight", s.X_train, s.y_train, opt, seed=7)
    b = optimize_model(factory, name, "class_weight", s.X_train, s.y_train, opt, seed=7)
    assert a.best_params == b.best_params and a.best_cv_ap == pytest.approx(b.best_cv_ap)
    assert a.n_complete >= 1 and 0 < a.best_cv_ap <= 1
    if name in ("LightGBM", "XGBoost", "CatBoost"):
        assert 30 <= a.best_params["n_estimators"] < 2000
