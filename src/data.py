"""Dataset loading, type coercion, target encoding and stratified splitting."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as pdt
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def is_text_series(series: pd.Series) -> bool:
    """True for object / string / category columns (works on pandas 2 and 3)."""
    return not (pdt.is_numeric_dtype(series) or pdt.is_datetime64_any_dtype(series))


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read the raw CSV without altering values (column names are stripped)."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Download the IBM Telco Customer Churn CSV and place it at "
            "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv (see data/README.md), "
            "or pass --data <path>."
        )
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    logger.info("Loaded %s rows x %s columns from %s", len(df), df.shape[1], csv_path)
    return df


def coerce_types(df: pd.DataFrame, numeric_columns: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Deterministic, data-independent cleaning (safe to apply before splitting).

    * strips whitespace in text columns and turns blank strings into missing values;
    * parses ``numeric_columns`` as numbers (unparseable -> NaN);
    * applies the business rule ``tenure == 0`` and missing ``TotalCharges`` -> 0
      (a customer with no completed billing period has been billed nothing).

    Nothing here is estimated from data, so it cannot leak information between splits.
    """
    out = df.copy()
    for col in out.columns:
        if col in numeric_columns:
            continue
        if is_text_series(out[col]):
            cleaned = out[col].astype("object").map(lambda v: v.strip() if isinstance(v, str) else v)
            out[col] = cleaned.replace("", np.nan)
    for col in numeric_columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if {"tenure", "TotalCharges"}.issubset(out.columns):
        mask = out["tenure"].eq(0) & out["TotalCharges"].isna()
        out.loc[mask, "TotalCharges"] = 0.0
    return out


def encode_target(series: pd.Series, positive: str, negative: str) -> pd.Series:
    """Map the Yes/No target to 1/0, rejecting anything unexpected."""
    cleaned = series.astype("object").map(lambda v: str(v).strip().lower() if pd.notna(v) else None)
    mapping = {positive.lower(): 1, negative.lower(): 0}
    encoded = cleaned.map(mapping)
    if encoded.isna().any():
        bad = sorted({str(v) for v in series[encoded.isna()].unique()})
        raise ValueError(f"Unexpected or missing target values: {bad}. Expected {list(mapping)}.")
    return encoded.astype(int)


@dataclass
class PreparedData:
    """Features, integer target and (optional) identifiers."""

    X: pd.DataFrame
    y: pd.Series
    ids: pd.Series | None
    dropped_duplicates: int = 0


def prepare_dataset(raw: pd.DataFrame, cfg: dict[str, Any]) -> PreparedData:
    """Clean the raw frame and separate features, target and identifier columns.

    Exact duplicate rows (identical in *every* column, including the ID) are dropped.
    Rows that merely look alike but have different IDs are kept.
    """
    data_cfg = cfg["data"]
    target = data_cfg["target"]
    if target not in raw.columns:
        raise ValueError(f"Target column {target!r} not found. Columns: {list(raw.columns)}")
    if raw.empty:
        raise ValueError("The dataset is empty.")

    before = len(raw)
    frame = raw.drop_duplicates().reset_index(drop=True)
    dropped = before - len(frame)
    if dropped:
        logger.warning("Dropped %s exact duplicate rows", dropped)

    frame = coerce_types(frame, data_cfg["numeric_columns"])
    y = encode_target(frame[target], data_cfg["positive_label"], data_cfg["negative_label"])
    id_cols = [c for c in data_cfg["id_columns"] if c in frame.columns]
    ids = frame[id_cols[0]].copy() if id_cols else None
    X = frame.drop(columns=[target, *id_cols])
    if X.shape[1] == 0:
        raise ValueError("No feature columns remain after removing target and ID columns.")
    return PreparedData(X=X, y=y, ids=ids, dropped_duplicates=dropped)


@dataclass
class SplitData:
    """Stratified train / validation / test partitions."""

    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.X_train), "validation": len(self.X_valid), "test": len(self.X_test)}


def stratified_split(X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any]) -> SplitData:
    """Create stratified train/validation/test splits (default 60/20/20, seed 42)."""
    seed = cfg["project"]["random_state"]
    split = cfg["split"]
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, train_size=split["train_size"], random_state=seed, stratify=y
    )
    test_share = split["test_size"] / (split["valid_size"] + split["test_size"])
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_rest, y_rest, test_size=test_share, random_state=seed, stratify=y_rest
    )
    logger.info(
        "Split sizes - train %s | validation %s | test %s",
        len(X_train), len(X_valid), len(X_test),
    )
    return SplitData(X_train, X_valid, X_test, y_train, y_valid, y_test)


def save_splits(split: SplitData, ids: pd.Series | None, out_dir: str | Path, target: str) -> None:
    """Persist the splits (with identifiers when present) under ``data/processed``."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name, X, y in (
        ("train", split.X_train, split.y_train),
        ("valid", split.X_valid, split.y_valid),
        ("test", split.X_test, split.y_test),
    ):
        frame = X.copy()
        frame[target] = y
        if ids is not None:
            frame.insert(0, ids.name or "id", ids.loc[X.index])
        frame.to_csv(folder / f"{name}.csv", index=False)
