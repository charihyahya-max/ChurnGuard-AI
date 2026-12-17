"""Configuration loading, artifact paths and logging setup."""

from __future__ import annotations

import copy
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
VALID_MODES = ("fast", "full")

logger = logging.getLogger(__name__)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict where ``override`` is recursively merged onto ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(
    path: str | Path | None = None,
    mode: str = "fast",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load ``config.yaml``, apply the run mode block and optional overrides.

    Args:
        path: Config file location (defaults to the repository ``config.yaml``).
        mode: ``"fast"`` or ``"full"``.
        overrides: Nested dict merged last (used by the CLI and tests).

    Returns:
        The resolved configuration dictionary.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    modes = raw.pop("modes", {})
    cfg = deep_merge(raw, modes.get(mode, {}))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["mode"] = mode
    _check_config(cfg)
    return cfg


def _check_config(cfg: dict[str, Any]) -> None:
    split = cfg["split"]
    total = split["train_size"] + split["valid_size"] + split["test_size"]
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split sizes must sum to 1.0, got {total}")
    if cfg["cv"]["n_splits"] < 2:
        raise ValueError("cv.n_splits must be >= 2")
    if cfg["threshold"]["strategy"] not in {"f1", "business", "default"}:
        raise ValueError("threshold.strategy must be one of: f1, business, default")
    if cfg["feature_engineering"]["mode"] not in {"auto", "on", "off"}:
        raise ValueError("feature_engineering.mode must be one of: auto, on, off")


@dataclass(frozen=True)
class ArtifactPaths:
    """Standard output locations below the artifacts directory."""

    root: Path

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def create(self) -> "ArtifactPaths":
        for folder in (self.models, self.figures, self.metrics, self.reports):
            folder.mkdir(parents=True, exist_ok=True)
        return self


def artifact_paths(cfg: dict[str, Any], root: str | Path | None = None) -> ArtifactPaths:
    """Build :class:`ArtifactPaths` from config (or an explicit root)."""
    base = Path(root) if root else PROJECT_ROOT / cfg["paths"]["artifacts_dir"]
    return ArtifactPaths(base)


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> None:
    """Configure console (and optional file) logging; safe to call repeatedly."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    # Third-party libraries are chatty at INFO.
    for noisy in ("matplotlib", "numba", "shap", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
