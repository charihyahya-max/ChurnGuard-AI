"""Small shared helpers: JSON export, seeding, version capture, markdown tables."""

from __future__ import annotations

import json
import platform
import random
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TRACKED_PACKAGES = (
    "numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm",
    "catboost", "optuna", "shap", "matplotlib", "seaborn", "joblib",
)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas/Path objects into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if np.isnan(value) or np.isinf(value) else value
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.to_dict())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: str | Path) -> Path:
    """Write ``obj`` as indented UTF-8 JSON, creating parent folders."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(obj), handle, indent=2, ensure_ascii=False)
    return target


def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def set_global_seed(seed: int) -> None:
    """Seed Python and NumPy RNGs (estimators receive explicit seeds too)."""
    random.seed(seed)
    np.random.seed(seed)


def library_versions() -> dict[str, str]:
    """Return the installed versions of the libraries that affect results."""
    versions: dict[str, str] = {"python": platform.python_version(), "platform": platform.platform()}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def df_to_markdown(df: pd.DataFrame, float_digits: int = 4, index: bool = False) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table (no extra deps)."""
    frame = df.reset_index() if index else df
    headers = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for value in row.tolist():
            if isinstance(value, (float, np.floating)):
                cells.append("" if np.isnan(value) else f"{value:.{float_digits}f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
