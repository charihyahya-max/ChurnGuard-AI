"""Cross-validated comparisons: models, feature sets and class-imbalance strategies.

All comparisons use the *training split only* and the *same* stratified folds, with every
transformation (feature engineering, imputation, encoding, resampling) refitted inside
each fold through the pipeline.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.models import PipelineFactory

logger = logging.getLogger(__name__)

SCORING: dict[str, Any] = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}
METRICS = tuple(SCORING)
SIMPLICITY_ORDER = {"none": 0, "class_weight": 1, "undersample": 2, "smote": 3}


def make_cv(n_splits: int, seed: int) -> StratifiedKFold:
    """Stratified, shuffled K-fold with a fixed seed (identical folds across models)."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cv_evaluate(pipeline: Any, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> pd.DataFrame:
    """Run cross-validation and return one row of scores per fold (incl. fit time)."""
    result = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING, n_jobs=1, error_score="raise")
    folds = pd.DataFrame({metric: result[f"test_{metric}"] for metric in METRICS})
    folds["fit_time_s"] = result["fit_time"]
    folds["fold"] = np.arange(1, len(folds) + 1)
    return folds


def summarise_folds(folds: pd.DataFrame) -> dict[str, float]:
    """Mean and standard deviation of every metric across folds."""
    row: dict[str, float] = {}
    for metric in (*METRICS, "fit_time_s"):
        row[f"{metric}_mean"] = float(folds[metric].mean())
        row[f"{metric}_std"] = float(folds[metric].std(ddof=0))
    return row


def benchmark_models(
    names: list[str], factory: PipelineFactory, X: pd.DataFrame, y: pd.Series,
    cv: StratifiedKFold, strategy: str = "class_weight",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benchmark every model; returns (summary sorted by AP, per-fold scores).

    A model that fails (e.g. a library problem on this machine) is skipped with a clear
    log message instead of aborting the whole pipeline.
    """
    rows: list[dict[str, Any]] = []
    fold_frames: list[pd.DataFrame] = []
    for name in names:
        start = time.perf_counter()
        try:
            pipe = factory.pipeline(name, strategy="none" if name == "Dummy" else strategy)
            folds = cv_evaluate(pipe, X, y, cv)
        except Exception as exc:  # noqa: BLE001 - keep the pipeline alive, report loudly
            logger.error("Model %s FAILED and is excluded from the benchmark: %s", name, exc)
            continue
        folds.insert(0, "model", name)
        fold_frames.append(folds)
        row = {"model": name, **summarise_folds(folds)}
        rows.append(row)
        logger.info(
            "%-22s AP=%.4f±%.4f  ROC-AUC=%.4f  F1=%.4f  recall=%.4f  fit=%.2fs  (wall %.1fs)",
            name, row["average_precision_mean"], row["average_precision_std"], row["roc_auc_mean"],
            row["f1_mean"], row["recall_mean"], row["fit_time_s_mean"], time.perf_counter() - start,
        )
    if not rows:
        raise RuntimeError("No model could be benchmarked.")
    summary = pd.DataFrame(rows).sort_values("average_precision_mean", ascending=False).reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return summary, pd.concat(fold_frames, ignore_index=True)


def compare_feature_sets(
    X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold, reference_models: list[str],
    seed: int, n_jobs: int, n_estimators: int, strategy: str = "class_weight",
) -> pd.DataFrame:
    """Baseline vs engineered features under identical folds, models and settings."""
    rows: list[dict[str, Any]] = []
    for use_engineered in (False, True):
        factory = PipelineFactory(X, y, seed=seed, n_jobs=n_jobs, n_estimators=n_estimators,
                                  use_engineered=use_engineered)
        for name in reference_models:
            folds = cv_evaluate(factory.pipeline(name, strategy=strategy), X, y, cv)
            rows.append({
                "feature_set": "engineered" if use_engineered else "baseline",
                "model": name,
                "n_input_features": len(factory.numeric) + len(factory.categorical),
                **summarise_folds(folds),
                "ap_folds": folds["average_precision"].tolist(),
            })
            logger.info("Feature set %-10s %-20s AP=%.4f F1=%.4f",
                        rows[-1]["feature_set"], name, rows[-1]["average_precision_mean"], rows[-1]["f1_mean"])
    return pd.DataFrame(rows)


def decide_feature_set(comparison: pd.DataFrame, min_improvement: float) -> tuple[bool, float, float]:
    """Return (use_engineered, mean AP gain, paired standard error of the gain).

    The decision uses training-CV only. Folds are identical for both feature sets, so the
    per-fold differences are paired; the standard error tells whether a gain is
    distinguishable from fold-to-fold noise.
    """
    folds = {(r.feature_set, r.model): np.asarray(r.ap_folds) for r in comparison.itertuples()}
    models = sorted(comparison["model"].unique())
    deltas = np.mean([folds[("engineered", m)] - folds[("baseline", m)] for m in models], axis=0)
    gain = float(deltas.mean())
    se = float(deltas.std(ddof=1) / np.sqrt(len(deltas))) if len(deltas) > 1 else float("nan")
    return gain > min_improvement, gain, se


def compare_imbalance(
    names: list[str], factory: PipelineFactory, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold,
    strategies: list[str],
) -> pd.DataFrame:
    """Compare imbalance strategies per model (SMOTE/undersampling live inside folds)."""
    rows: list[dict[str, Any]] = []
    for name in names:
        for strategy in strategies:
            if name == "Dummy":
                continue
            try:
                folds = cv_evaluate(factory.pipeline(name, strategy=strategy), X, y, cv)
            except Exception as exc:  # noqa: BLE001
                logger.error("Imbalance strategy %s failed for %s: %s", strategy, name, exc)
                continue
            rows.append({"model": name, "strategy": strategy, **summarise_folds(folds)})
            logger.info("Imbalance %-22s %-13s AP=%.4f F1=%.4f recall=%.4f precision=%.4f",
                        name, strategy, rows[-1]["average_precision_mean"], rows[-1]["f1_mean"],
                        rows[-1]["recall_mean"], rows[-1]["precision_mean"])
    return pd.DataFrame(rows)


def choose_strategies(comparison: pd.DataFrame, tolerance: float) -> dict[str, str]:
    """Pick, per model, the strategy with the best CV average precision.

    Strategies within ``tolerance`` of the best are considered tied and the *simplest*
    one wins (none < class_weight < undersample < SMOTE): resampling must earn its place.
    """
    chosen: dict[str, str] = {}
    for name, group in comparison.groupby("model"):
        best = group["average_precision_mean"].max()
        tied = group[group["average_precision_mean"] >= best - tolerance]
        tied = tied.assign(order=tied["strategy"].map(SIMPLICITY_ORDER)).sort_values(["order", "average_precision_mean"],
                                                                                    ascending=[True, False])
        chosen[str(name)] = str(tied.iloc[0]["strategy"])
    return chosen
