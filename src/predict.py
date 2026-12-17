"""Score new customers with the saved pipeline (never retrains).

    python -m src.predict --input data/new_customers.csv [--output predictions.csv]

The saved pipeline contains feature engineering, imputation, encoding and the model, so
prediction applies exactly the preprocessing learned at training time.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import PROJECT_ROOT, setup_logging
from src.evaluation import risk_category
from src.utils import library_versions, load_json
from src.validation import InputValidationError, validate_prediction_input

logger = logging.getLogger(__name__)
DEFAULT_MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
VERSION_SENSITIVE = ("scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "catboost", "pandas", "numpy")


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained artifacts are missing."""


def load_artifacts(model_dir: str | Path = DEFAULT_MODEL_DIR) -> tuple[Any, dict[str, Any]]:
    """Load the fitted pipeline and its metadata (only load files you trust: joblib uses pickle)."""
    folder = Path(model_dir)
    pipeline_path, metadata_path = folder / "best_pipeline.joblib", folder / "model_metadata.json"
    if not pipeline_path.exists() or not metadata_path.exists():
        raise ModelNotFoundError(
            f"Trained model not found in {folder}. Run `python -m src.train --data <csv>` first."
        )
    metadata = load_json(metadata_path)
    installed = library_versions()
    for package in VERSION_SENSITIVE:
        trained, now = metadata.get("library_versions", {}).get(package), installed.get(package)
        if trained and now and trained.split(".")[:2] != now.split(".")[:2]:
            logger.warning("%s version differs from training (%s -> %s); results may change or loading may fail.",
                           package, trained, now)
    return joblib.load(pipeline_path), metadata


def predict_frame(
    df: pd.DataFrame, pipeline: Any, metadata: dict[str, Any], threshold: float | None = None
) -> pd.DataFrame:
    """Return identifiers, churn probability, predicted class, risk band and threshold.

    Raises:
        InputValidationError: for empty input or missing required columns.
    """
    required = metadata["input_columns"]
    validate_prediction_input(df, required, metadata["numeric_input_columns"], metadata.get("categorical_levels"))
    info = metadata["threshold"]
    used_threshold = float(info["threshold"] if threshold is None else threshold)
    if not 0.0 < used_threshold < 1.0:
        raise InputValidationError(f"threshold must be between 0 and 1 (exclusive), got {used_threshold}")

    probabilities = pipeline.predict_proba(df[required].copy())[:, 1]
    out = pd.DataFrame(index=df.index)
    id_cols = [c for c in metadata.get("id_columns", []) if c in df.columns]
    if id_cols:
        out[id_cols[0]] = df[id_cols[0]].to_numpy()
    else:
        out["row_number"] = range(len(df))
    out["churn_probability"] = probabilities.round(6)
    out["predicted_churn"] = (probabilities >= used_threshold).astype(int)
    out["risk_category"] = risk_category(probabilities, used_threshold, info["medium_fraction_of_threshold"])
    out["threshold"] = used_threshold
    return out.reset_index(drop=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict customer churn with the trained ChurnGuard AI pipeline.")
    parser.add_argument("--input", required=True, help="CSV with the original customer columns.")
    parser.add_argument("--output", default=None, help="Write predictions to this CSV (default: print).")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Folder with the saved artifacts.")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override the validation-selected threshold (not recommended).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns a process exit code (0 ok, 2 missing file, 3 invalid input)."""
    args = parse_args(argv)
    setup_logging()
    try:
        input_path = Path(args.input)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        df = pd.read_csv(input_path)
        df.columns = [str(c).strip() for c in df.columns]
        pipeline, metadata = load_artifacts(args.model_dir)
        result = predict_frame(df, pipeline, metadata, args.threshold)
    except (FileNotFoundError, InputValidationError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, FileNotFoundError) else 3
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        logger.info("Wrote %s predictions to %s", len(result), args.output)
    else:
        print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
