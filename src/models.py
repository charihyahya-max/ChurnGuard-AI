"""Model registry: estimators, default parameters, imbalance handling, pipeline factory."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing import build_model_pipeline, detect_columns_after_features

logger = logging.getLogger(__name__)

MODEL_NAMES = (
    "Dummy", "LogisticRegression", "DecisionTree", "RandomForest", "ExtraTrees",
    "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost",
)
BOOSTERS = ("XGBoost", "LightGBM", "CatBoost")
NEEDS_SCALING = ("LogisticRegression",)
IMBALANCE_STRATEGIES = ("none", "class_weight", "undersample", "smote")

#: Sensible starting parameters; also the first (enqueued) Optuna trial per model.
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "Dummy": {},
    "LogisticRegression": {"C": 1.0},
    "DecisionTree": {"max_depth": 5, "min_samples_leaf": 20},
    "RandomForest": {"max_depth": 10, "min_samples_leaf": 5, "max_features": "sqrt"},
    "ExtraTrees": {"max_depth": 12, "min_samples_leaf": 3, "max_features": "sqrt"},
    "HistGradientBoosting": {"learning_rate": 0.05, "max_depth": 4, "max_leaf_nodes": 15,
                             "min_samples_leaf": 30, "l2_regularization": 1.0},
    "XGBoost": {"learning_rate": 0.05, "max_depth": 4, "min_child_weight": 3, "subsample": 0.85,
                "colsample_bytree": 0.85, "reg_lambda": 2.0, "reg_alpha": 1e-3, "gamma": 0.0},
    "LightGBM": {"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 30, "subsample": 0.85,
                 "colsample_bytree": 0.85, "reg_lambda": 2.0, "reg_alpha": 1e-3},
    "CatBoost": {"learning_rate": 0.05, "depth": 5, "l2_leaf_reg": 5.0, "random_strength": 1.0,
                 "bagging_temperature": 0.5, "bootstrap_type": "Bayesian"},
}


def make_sampler(strategy: str, seed: int) -> Any | None:
    """Return the resampler for a strategy (``None`` for none/class_weight)."""
    if strategy == "undersample":
        return RandomUnderSampler(random_state=seed)
    if strategy == "smote":
        return SMOTE(random_state=seed, k_neighbors=5)
    return None


def make_estimator(
    name: str,
    params: dict[str, Any] | None = None,
    *,
    seed: int = 42,
    n_jobs: int = 1,
    n_estimators: int = 200,
    strategy: str = "none",
    scale_pos_weight: float = 1.0,
) -> Any:
    """Instantiate an estimator with class-imbalance handling applied when requested.

    ``class_weight`` means ``class_weight="balanced"`` for scikit-learn models and
    ``scale_pos_weight`` (negatives/positives of the *training* labels) for boosters.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}. Available: {MODEL_NAMES}")
    if strategy not in IMBALANCE_STRATEGIES:
        raise ValueError(f"Unknown imbalance strategy {strategy!r}. Available: {IMBALANCE_STRATEGIES}")
    p = {**DEFAULT_PARAMS[name], **(params or {})}
    weighted = strategy == "class_weight"

    if name == "Dummy":
        return DummyClassifier(strategy="prior")
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=3000, random_state=seed,
                                  class_weight="balanced" if weighted else None, **p)
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=seed, class_weight="balanced" if weighted else None, **p)
    if name == "RandomForest":
        p.setdefault("n_estimators", n_estimators)
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs,
                                      class_weight="balanced_subsample" if weighted else None, **p)
    if name == "ExtraTrees":
        p.setdefault("n_estimators", n_estimators)
        return ExtraTreesClassifier(random_state=seed, n_jobs=n_jobs,
                                    class_weight="balanced" if weighted else None, **p)
    if name == "HistGradientBoosting":
        p.setdefault("max_iter", n_estimators)
        return HistGradientBoostingClassifier(random_state=seed, class_weight="balanced" if weighted else None, **p)
    if name == "XGBoost":
        p.setdefault("n_estimators", n_estimators)
        return XGBClassifier(objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
                             random_state=seed, n_jobs=n_jobs, verbosity=0,
                             scale_pos_weight=scale_pos_weight if weighted else 1.0, **p)
    if name == "LightGBM":
        p.setdefault("n_estimators", n_estimators)
        return LGBMClassifier(objective="binary", random_state=seed, n_jobs=n_jobs, verbose=-1,
                              subsample_freq=1, deterministic=True, force_row_wise=True,
                              scale_pos_weight=scale_pos_weight if weighted else 1.0, **p)
    p.setdefault("n_estimators", n_estimators)  # CatBoost: alias of ``iterations``
    return CatBoostClassifier(loss_function="Logloss", eval_metric="PRAUC", random_seed=seed,
                              thread_count=n_jobs, verbose=0, allow_writing_files=False,
                              scale_pos_weight=scale_pos_weight if weighted else 1.0, **p)


@dataclass
class PipelineFactory:
    """Builds consistent pipelines for one training split and feature set."""

    X_train: pd.DataFrame
    y_train: pd.Series
    seed: int = 42
    n_jobs: int = 1
    n_estimators: int = 200
    use_engineered: bool = True
    numeric: list[str] = field(init=False)
    categorical: list[str] = field(init=False)
    scale_pos_weight: float = field(init=False)

    def __post_init__(self) -> None:
        self.numeric, self.categorical = detect_columns_after_features(self.X_train, self.use_engineered)
        positives = int((self.y_train == 1).sum())
        negatives = int((self.y_train == 0).sum())
        self.scale_pos_weight = float(negatives / max(positives, 1))

    def estimator(self, name: str, params: dict[str, Any] | None = None, strategy: str = "none") -> Any:
        return make_estimator(name, params, seed=self.seed, n_jobs=self.n_jobs, n_estimators=self.n_estimators,
                              strategy=strategy, scale_pos_weight=self.scale_pos_weight)

    def pipeline(self, name: str, params: dict[str, Any] | None = None, strategy: str = "none") -> ImbPipeline:
        """Unfitted ``features -> preprocess -> [sampler] -> model`` pipeline."""
        return build_model_pipeline(
            self.numeric, self.categorical, self.estimator(name, params, strategy),
            use_engineered=self.use_engineered, scale=name in NEEDS_SCALING,
            sampler=make_sampler(strategy, self.seed),
        )
