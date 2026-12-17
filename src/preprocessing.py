"""Column detection and the scikit-learn preprocessing pipeline."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from pandas.api import types as pdt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import ChurnFeatureEngineer

logger = logging.getLogger(__name__)


def detect_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into numeric and categorical automatically (pandas 2 and 3 safe).

    Booleans, strings, objects and categories are categorical; everything else numeric.
    """
    numeric: list[str] = []
    categorical: list[str] = []
    for col in X.columns:
        series = X[col]
        if pdt.is_bool_dtype(series) or not pdt.is_numeric_dtype(series):
            categorical.append(col)
        else:
            numeric.append(col)
    return numeric, categorical


def build_column_transformer(
    numeric: list[str], categorical: list[str], scale: bool = False
) -> ColumnTransformer:
    """Imputation, one-hot encoding (unknown-safe) and optional scaling.

    The transformer only holds *unfitted* statistics; fitting happens on training data
    inside each pipeline / cross-validation fold.
    """
    if not numeric and not categorical:
        raise ValueError("No numeric or categorical columns to preprocess.")
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps), numeric))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_preprocessing_pipeline(
    numeric: list[str], categorical: list[str], use_engineered: bool, scale: bool
) -> Pipeline:
    """Feature engineering followed by the column transformer (all unfitted)."""
    return Pipeline([
        ("features", ChurnFeatureEngineer(add_features=use_engineered)),
        ("preprocess", build_column_transformer(numeric, categorical, scale=scale)),
    ])


def build_model_pipeline(
    numeric: list[str],
    categorical: list[str],
    estimator: Any,
    use_engineered: bool,
    scale: bool = False,
    sampler: Any | None = None,
) -> ImbPipeline:
    """Full pipeline: features -> preprocess -> [resampler] -> model.

    The optional resampler (undersampling / SMOTE) lives *inside* the pipeline, so it is
    applied to training folds only and is skipped automatically at prediction time.
    """
    steps: list[tuple[str, Any]] = [
        ("features", ChurnFeatureEngineer(add_features=use_engineered)),
        ("preprocess", build_column_transformer(numeric, categorical, scale=scale)),
    ]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


def detect_columns_after_features(X_train: pd.DataFrame, use_engineered: bool) -> tuple[list[str], list[str]]:
    """Detect numeric/categorical columns *after* the (stateless) feature step."""
    engineer = ChurnFeatureEngineer(add_features=use_engineered).fit(X_train)
    return detect_columns(engineer.transform(X_train))
