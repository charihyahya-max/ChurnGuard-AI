"""Dataset validation (training time) and input validation (prediction time)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api import types as pdt

from src.data import is_text_series
from src.utils import save_json

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when the training dataset fails a blocking validation check."""


class InputValidationError(ValueError):
    """Raised when prediction input cannot be scored (e.g. missing columns)."""


@dataclass
class ValidationReport:
    """Result of :func:`validate_dataset`."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_invalid(self) -> None:
        """Raise :class:`DataValidationError` listing every blocking problem."""
        if self.errors:
            raise DataValidationError("Dataset validation failed:\n- " + "\n- ".join(self.errors))

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, **self.info}

    def to_markdown(self) -> str:
        """Human-readable data quality report."""
        info = self.info
        lines = ["# Data Quality Report", ""]
        lines.append(f"**Status:** {'PASSED' if self.ok else 'FAILED'}  ")
        lines.append(f"**Rows:** {info.get('n_rows')} | **Columns:** {info.get('n_columns')}")
        lines.append("")
        lines.append("## Blocking errors")
        lines.extend([f"- {e}" for e in self.errors] or ["- none"])
        lines.append("")
        lines.append("## Warnings")
        lines.extend([f"- {w}" for w in self.warnings] or ["- none"])
        lines.append("")
        target = info.get("target_distribution", {})
        if target:
            lines.append("## Target distribution")
            for label, stats in target.items():
                lines.append(f"- `{label}`: {stats['count']} ({stats['share']:.2%})")
            lines.append("")
        missing = info.get("missing_values", {})
        lines.append("## Missing values (including blank strings)")
        lines.extend([f"- `{c}`: {n}" for c, n in missing.items()] or ["- none"])
        lines.append("")
        lines.append("## Duplicates")
        lines.append(f"- exact duplicate rows: {info.get('duplicate_rows', 0)}")
        lines.append(f"- duplicate identifiers: {info.get('duplicate_ids', 0)}")
        lines.append(f"- rows identical apart from the identifier: {info.get('duplicate_rows_ignoring_id', 0)}")
        lines.append("")
        lines.append("## Columns stored with an unexpected type")
        lines.extend([f"- `{c}`: {d}" for c, d in info.get("dtype_issues", {}).items()] or ["- none"])
        lines.append("")
        lines.append("## Outliers (IQR rule, 1.5 x IQR)")
        for col, stats in info.get("outliers", {}).items():
            lines.append(f"- `{col}`: {stats['count']} rows ({stats['share']:.2%}); bounds [{stats['lower']:.2f}, {stats['upper']:.2f}]")
        if not info.get("outliers"):
            lines.append("- none computed")
        return "\n".join(lines) + "\n"


def _blank_count(series: pd.Series) -> int:
    if not is_text_series(series):
        return 0
    return int(series.astype("object").map(lambda v: isinstance(v, str) and v.strip() == "").sum())


def validate_dataset(df: pd.DataFrame, cfg: dict[str, Any]) -> ValidationReport:
    """Run all data quality checks on the *raw* frame as read from CSV.

    Blocking problems (missing target, invalid target values, missing required
    columns, empty data) are reported as errors; everything else is a warning.
    """
    report = ValidationReport()
    data_cfg = cfg["data"]
    target = data_cfg["target"]
    id_cols = [c for c in data_cfg["id_columns"] if c in df.columns]
    report.info["n_rows"] = int(len(df))
    report.info["n_columns"] = int(df.shape[1])

    if df.empty:
        report.errors.append("The dataset contains no rows.")
        return report

    # --- schema ---------------------------------------------------------------------
    if target not in df.columns:
        report.errors.append(f"Target column '{target}' is missing. Found: {list(df.columns)}")
    required = [c for c in data_cfg["required_columns"] if c not in df.columns]
    if required and cfg.get("feature_engineering", {}).get("mode") != "off":
        report.errors.append(f"Required feature columns are missing: {required}")
    elif required:
        report.warnings.append(f"Expected feature columns are missing: {required}")

    expected = data_cfg.get("expected_rows")
    tolerance = data_cfg.get("expected_rows_tolerance", 0.05)
    if expected and abs(len(df) - expected) > tolerance * expected:
        report.warnings.append(
            f"Row count {len(df)} differs from the expected ~{expected} by more than {tolerance:.0%}; "
            "check that this is the intended dataset."
        )

    # --- missing values -------------------------------------------------------------
    missing: dict[str, int] = {}
    for col in df.columns:
        count = int(df[col].isna().sum()) + _blank_count(df[col])
        if count:
            missing[col] = count
    report.info["missing_values"] = missing
    for col, count in missing.items():
        report.warnings.append(
            f"'{col}' has {count} missing/blank values ({count / len(df):.2%}); handled by cleaning rules and training-only imputation inside the pipeline."
        )

    # --- duplicates -----------------------------------------------------------------
    n_dup_rows = int(df.duplicated().sum())
    report.info["duplicate_rows"] = n_dup_rows
    if n_dup_rows:
        report.warnings.append(f"{n_dup_rows} exact duplicate rows will be dropped.")
    n_dup_ids = 0
    if id_cols:
        n_dup_ids = int(df[id_cols[0]].duplicated().sum())
        if n_dup_ids:
            report.warnings.append(f"{n_dup_ids} duplicated values in identifier column '{id_cols[0]}'.")
    report.info["duplicate_ids"] = n_dup_ids
    non_id = [c for c in df.columns if c not in id_cols]
    report.info["duplicate_rows_ignoring_id"] = int(df.duplicated(subset=non_id).sum()) - n_dup_rows if non_id else 0

    # --- data types -----------------------------------------------------------------
    dtype_issues: dict[str, str] = {}
    for col in df.columns:
        if col == target or col in id_cols:
            continue
        series = df[col]
        if is_text_series(series):
            text = series.astype("object").map(lambda v: v.strip() if isinstance(v, str) else v)
            non_blank = text[text.notna() & (text != "")]
            if len(non_blank) == 0:
                continue
            parsed = pd.to_numeric(non_blank, errors="coerce")
            numeric_share = float(parsed.notna().mean())
            if col in data_cfg["numeric_columns"] or numeric_share >= 0.9:
                bad = int(parsed.isna().sum())
                dtype_issues[col] = (
                    f"stored as text although numeric; {bad} non-numeric values become missing; "
                    f"{_blank_count(series)} blank strings"
                )
                if bad / len(non_blank) > 0.05:
                    report.errors.append(f"Column '{col}' is mostly non-numeric but is configured as numeric.")
        elif col in data_cfg["numeric_columns"] and not pdt.is_numeric_dtype(series):
            dtype_issues[col] = f"expected numeric, found {series.dtype}"
    report.info["dtype_issues"] = dtype_issues
    for col, issue in dtype_issues.items():
        report.warnings.append(f"Column '{col}': {issue}.")

    # --- target ----------------------------------------------------------------------
    if target in df.columns:
        labels = df[target].astype("object").map(lambda v: str(v).strip() if pd.notna(v) else "<missing>")
        counts = labels.value_counts()
        report.info["target_distribution"] = {
            str(k): {"count": int(v), "share": float(v / len(df))} for k, v in counts.items()
        }
        allowed = {data_cfg["positive_label"], data_cfg["negative_label"]}
        invalid = sorted(set(counts.index) - allowed)
        if invalid:
            report.errors.append(f"Target '{target}' contains unexpected values: {invalid}; expected {sorted(allowed)}.")
        elif data_cfg["positive_label"] in counts.index:
            positive_share = counts[data_cfg["positive_label"]] / len(df)
            if positive_share < 0.05 or positive_share > 0.95:
                report.warnings.append(f"Severe class imbalance: positive share is {positive_share:.2%}.")
            if len(counts) < 2:
                report.errors.append("Target has only one class; a classifier cannot be trained.")

    # --- constant / high-cardinality columns ------------------------------------------
    for col in df.columns:
        if col == target or col in id_cols:
            continue
        n_unique = df[col].nunique(dropna=True)
        if n_unique <= 1:
            report.warnings.append(f"Column '{col}' is constant.")
        elif is_text_series(df[col]) and n_unique > 50 and col not in data_cfg["numeric_columns"]:
            report.warnings.append(f"Column '{col}' has high cardinality ({n_unique} levels).")

    # --- outliers (IQR rule on numeric columns) --------------------------------------
    outliers: dict[str, dict[str, float]] = {}
    for col in data_cfg["numeric_columns"]:
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        outliers[col] = {"count": count, "share": count / len(values), "lower": float(lower), "upper": float(upper)}
    report.info["outliers"] = outliers

    level = logging.INFO if report.ok else logging.ERROR
    logger.log(level, "Dataset validation %s: %s errors, %s warnings",
               "passed" if report.ok else "FAILED", len(report.errors), len(report.warnings))
    return report


def save_validation_report(report: ValidationReport, reports_dir: str | Path) -> None:
    """Write the data-quality report as JSON and Markdown."""
    folder = Path(reports_dir)
    folder.mkdir(parents=True, exist_ok=True)
    save_json(report.to_dict(), folder / "data_quality_report.json")
    (folder / "data_quality_report.md").write_text(report.to_markdown(), encoding="utf-8")


# ------------------------------------------------------------------ prediction input ----
def validate_prediction_input(
    df: pd.DataFrame,
    required_columns: list[str],
    numeric_columns: list[str],
    categorical_levels: dict[str, list[str]] | None = None,
) -> list[str]:
    """Validate new customers before scoring.

    Raises:
        InputValidationError: if the frame is empty, has duplicated column names or is
            missing any column the model was trained on.

    Returns:
        Non-blocking warnings (unknown categories, unparseable numbers, missing values).
        Unknown categories are safe: the one-hot encoder maps them to all zeros.
    """
    if not isinstance(df, pd.DataFrame):
        raise InputValidationError("Input must be a pandas DataFrame.")
    if df.empty:
        raise InputValidationError("Input contains no rows.")
    if df.columns.duplicated().any():
        dupes = df.columns[df.columns.duplicated()].tolist()
        raise InputValidationError(f"Input has duplicated column names: {dupes}")
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise InputValidationError(
            f"Input is missing required columns: {missing}. Expected columns: {required_columns}"
        )

    warnings: list[str] = []
    for col in numeric_columns:
        if col not in df.columns:
            continue
        raw = df[col]
        parsed = pd.to_numeric(raw.astype("object").map(lambda v: v.strip() if isinstance(v, str) else v), errors="coerce")
        newly_missing = int((parsed.isna() & raw.notna() & (raw.astype("object") != "")).sum())
        if newly_missing:
            warnings.append(f"Column '{col}': {newly_missing} non-numeric values will be treated as missing.")
    for col, levels in (categorical_levels or {}).items():
        if col not in df.columns:
            continue
        seen = {str(v).strip() for v in df[col].dropna().unique()}
        unknown = sorted(seen - set(levels))
        if unknown:
            warnings.append(f"Column '{col}' contains categories unseen in training: {unknown}.")
    n_missing = int(df[required_columns].isna().sum().sum())
    if n_missing:
        warnings.append(f"{n_missing} missing cells in required columns will be imputed with training statistics.")
    for message in warnings:
        logger.warning(message)
    return warnings
