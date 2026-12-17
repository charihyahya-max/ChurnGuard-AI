"""Metrics, validation-based threshold selection, calibration and evaluation plots."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

logger = logging.getLogger(__name__)
CLASS_NAMES = ["Stays (0)", "Churns (1)"]


# ---------------------------------------------------------------------------- metrics ----
def classification_metrics(y_true: Any, probabilities: Any, threshold: float = 0.5) -> dict[str, Any]:
    """Threshold-dependent and threshold-free metrics plus the confusion-matrix counts."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc_average_precision": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
        "flagged_share": float(pred.mean()),
        "n": int(len(y)),
    }


def choose_threshold_by_f1(y_true: Any, probabilities: Any) -> tuple[float, float]:
    """Backward-compatible helper: best-F1 threshold on a 0.05-0.95 grid."""
    table = threshold_table(y_true, probabilities, np.round(np.arange(0.05, 0.9501, 0.005), 4), 1.0, 1.0)
    row = table.loc[table["f1"].idxmax()]
    return float(row["threshold"]), float(row["f1"])


# -------------------------------------------------------------------------- thresholds ----
def threshold_grid(cfg: dict[str, Any]) -> np.ndarray:
    """Candidate thresholds from the configuration."""
    t = cfg["threshold"]
    return np.round(np.arange(t["grid_min"], t["grid_max"] + t["grid_step"] / 2, t["grid_step"]), 4)


def threshold_table(y_true: Any, probabilities: Any, grid: np.ndarray,
                    cost_fn: float, cost_fp: float) -> pd.DataFrame:
    """Precision/recall/F1/cost for every candidate threshold (call with validation data)."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    rows = []
    for threshold in grid:
        pred = (p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({
            "threshold": float(threshold),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "flagged_share": float(pred.mean()),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "expected_cost": float(cost_fn * fn + cost_fp * fp),
            "cost_per_customer": float((cost_fn * fn + cost_fp * fp) / len(y)),
        })
    return pd.DataFrame(rows)


def compare_thresholds(y_valid: Any, p_valid: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """Select the operating threshold using **validation data only**.

    Candidates: ``default`` (0.50), ``best_f1`` (maximises validation F1) and
    ``business`` (minimises ``cost_fn*FN + cost_fp*FP`` with the configured relative costs).
    Ties are resolved towards the threshold closest to 0.50 (F1) or the higher recall (cost).
    """
    t_cfg = cfg["threshold"]
    table = threshold_table(y_valid, p_valid, threshold_grid(cfg),
                            t_cfg["cost_false_negative"], t_cfg["cost_false_positive"])
    best_f1 = table[table["f1"] >= table["f1"].max() - 1e-12]
    f1_threshold = float(best_f1.iloc[(best_f1["threshold"] - 0.5).abs().argsort().iloc[0]]["threshold"])
    cheapest = table[table["expected_cost"] <= table["expected_cost"].min() + 1e-12]
    business_threshold = float(cheapest.sort_values("recall", ascending=False).iloc[0]["threshold"])
    candidates = {"default": 0.5, "best_f1": f1_threshold, "business": business_threshold}
    selected_name = {"f1": "best_f1", "business": "business", "default": "default"}[t_cfg["strategy"]]
    summary = {
        name: classification_metrics(y_valid, p_valid, thr) for name, thr in candidates.items()
    }
    logger.info("Thresholds from validation data: %s | selected=%s (%.2f)",
                {k: round(v, 3) for k, v in candidates.items()}, selected_name, candidates[selected_name])
    return {"table": table, "candidates": candidates, "validation_metrics": summary,
            "selected_name": selected_name, "selected_threshold": candidates[selected_name]}


def risk_category(probabilities: Any, threshold: float, medium_fraction: float = 0.6) -> np.ndarray:
    """Operational risk bands: High >= threshold, Medium >= medium_fraction*threshold, else Low.

    These bands rank customers for action; they are not calibrated probabilities.
    """
    p = np.asarray(probabilities, dtype=float)
    return np.where(p >= threshold, "High", np.where(p >= medium_fraction * threshold, "Medium", "Low"))


def paired_bootstrap_ap_difference(y_true: Any, p_a: Any, p_b: Any, n_boot: int = 1000,
                                   seed: int = 42) -> dict[str, float]:
    """Bootstrap the average-precision difference (A - B) on the same rows (95% interval).

    Used to show whether the winner of a model comparison is distinguishable from the
    runner-up or whether the gap is within resampling noise.
    """
    y = np.asarray(y_true).astype(int)
    a, b = np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"difference": float(average_precision_score(y, a) - average_precision_score(y, b)),
            "ci_low": float(low), "ci_high": float(high), "n_boot": len(diffs),
            "significant": bool(low > 0 or high < 0)}


# ------------------------------------------------------------------------- calibration ----
def calibration_summary(y_true: Any, probabilities: Any, n_bins: int = 10) -> dict[str, Any]:
    """Brier score, expected/maximum calibration error and the reliability table."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    rows, ece, mce = [], 0.0, 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        confidence, observed = float(p[mask].mean()), float(y[mask].mean())
        gap = abs(observed - confidence)
        ece += mask.mean() * gap
        mce = max(mce, gap)
        rows.append({"bin": b, "n": int(mask.sum()), "mean_predicted": confidence,
                     "observed_rate": observed, "abs_gap": gap})
    return {"brier_score": float(brier_score_loss(y, p)), "ece": float(ece), "mce": float(mce),
            "bins": pd.DataFrame(rows)}


# ----------------------------------------------------------------------------- plots ----
def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix(y_true: Any, probabilities: Any, threshold: float, path: Path, title: str) -> Path:
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    cm = confusion_matrix(np.asarray(y_true).astype(int), pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm.sum():.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted", ylabel="Actual", title=f"{title}\nthreshold = {threshold:.2f}")
    return _save(fig, path)


def plot_roc_pr(y_true: Any, probabilities: Any, threshold: float, roc_path: Path, pr_path: Path,
                title: str) -> tuple[Path, Path]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, color="#4C72B0", lw=2, label=f"ROC-AUC = {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="chance")
    pred = (p >= threshold).astype(int)
    ax.scatter([((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)],
               [((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)],
               color="#C44E52", zorder=5, label=f"threshold {threshold:.2f}")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title=f"{title} - ROC curve")
    ax.legend(loc="lower right")
    _save(fig, roc_path)

    precision, recall, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(recall, precision, color="#55A868", lw=2,
            label=f"Average precision = {average_precision_score(y, p):.3f}")
    ax.axhline(y.mean(), ls="--", color="grey", label=f"prevalence = {y.mean():.3f}")
    ax.scatter([recall_score(y, pred, zero_division=0)], [precision_score(y, pred, zero_division=0)],
               color="#C44E52", zorder=5, label=f"threshold {threshold:.2f}")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"{title} - Precision-Recall curve", ylim=(0, 1.02))
    ax.legend(loc="upper right")
    _save(fig, pr_path)
    return roc_path, pr_path


def plot_f1_comparison(threshold_metrics: dict[str, dict[str, Any]], selected: str,
                       benchmark: pd.DataFrame | None, path: Path) -> Path:
    """Left: CV F1 (at 0.50) of every benchmarked model. Right: test F1 per threshold rule."""
    panels = 2 if benchmark is not None else 1
    fig, axes = plt.subplots(1, panels, figsize=(6.2 * panels, 4.6))
    axes = np.atleast_1d(axes)
    col = 0
    if benchmark is not None:
        data = benchmark.sort_values("f1_mean")
        axes[0].barh(data["model"], data["f1_mean"], xerr=data["f1_std"], color="#8172B2", capsize=3)
        axes[0].set(xlabel="F1 at threshold 0.50 (CV mean ± std)", title="Benchmark F1 (training CV)")
        col = 1
    names = list(threshold_metrics)
    values = [threshold_metrics[n]["f1"] for n in names]
    colors = ["#C44E52" if n == selected else "#4C72B0" for n in names]
    axes[col].bar([f"{n}\n({threshold_metrics[n]['threshold']:.2f})" for n in names], values, color=colors)
    for i, v in enumerate(values):
        axes[col].text(i, v + 0.005, f"{v:.3f}", ha="center")
    axes[col].set(ylabel="F1", title="Held-out test F1 by threshold rule\n(selected rule in red)",
                  ylim=(0, max(values) * 1.15 if values else 1))
    return _save(fig, path)


def plot_calibration(y_true: Any, probabilities: Any, n_bins: int, path: Path, title: str) -> Path:
    summary = calibration_summary(y_true, probabilities, n_bins)
    bins = summary["bins"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5.8, 6.4), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
    ax.plot(bins["mean_predicted"], bins["observed_rate"], "o-", color="#4C72B0", label="model")
    ax.set(ylabel="Observed churn rate", title=f"{title}\nBrier={summary['brier_score']:.3f}  ECE={summary['ece']:.3f}")
    ax.legend()
    ax2.hist(np.asarray(probabilities), bins=n_bins, range=(0, 1), color="#8C8C8C")
    ax2.set(xlabel="Predicted probability", ylabel="count")
    return _save(fig, path)


def plot_threshold_curves(table: pd.DataFrame, candidates: dict[str, float], selected: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(table["threshold"], table["precision"], label="precision", color="#4C72B0")
    ax.plot(table["threshold"], table["recall"], label="recall", color="#55A868")
    ax.plot(table["threshold"], table["f1"], label="F1", color="#C44E52", lw=2)
    cost = table["expected_cost"] / table["expected_cost"].max()
    ax.plot(table["threshold"], cost, label="expected cost (scaled)", color="#8172B2", ls=":")
    for name, thr in candidates.items():
        ax.axvline(thr, color="black", ls="--" if name != selected else "-", alpha=0.6, lw=1)
        ax.text(thr, 1.02, name, rotation=45, fontsize=8, ha="left")
    ax.set(xlabel="Decision threshold", ylabel="score", title="Validation-set threshold trade-offs", ylim=(0, 1.1))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(fig, path)


def compute_learning_curve(pipeline: Any, X: pd.DataFrame, y: pd.Series, cv_splits: int,
                           train_sizes: list[float], seed: int) -> pd.DataFrame:
    """Learning curve on the *training* split (average precision)."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    sizes, train_scores, valid_scores = learning_curve(
        pipeline, X, y, cv=cv, train_sizes=train_sizes, scoring="average_precision", n_jobs=1, shuffle=True,
        random_state=seed)
    return pd.DataFrame({
        "train_size": sizes,
        "train_ap_mean": train_scores.mean(axis=1), "train_ap_std": train_scores.std(axis=1),
        "cv_ap_mean": valid_scores.mean(axis=1), "cv_ap_std": valid_scores.std(axis=1),
    })


def plot_learning_curve(curve: pd.DataFrame, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for prefix, label, color in (("train", "training score", "#C44E52"), ("cv", "cross-validation score", "#4C72B0")):
        mean, std = curve[f"{prefix}_ap_mean"], curve[f"{prefix}_ap_std"]
        ax.plot(curve["train_size"], mean, "o-", color=color, label=label)
        ax.fill_between(curve["train_size"], mean - std, mean + std, color=color, alpha=0.15)
    ax.set(xlabel="Training examples", ylabel="Average precision", title=title)
    ax.legend()
    return _save(fig, path)


def classification_report_dict(y_true: Any, probabilities: Any, threshold: float) -> tuple[dict[str, Any], str]:
    """Scikit-learn classification report as (dict, text)."""
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    y = np.asarray(y_true).astype(int)
    names = ["Stays", "Churns"]
    return (classification_report(y, pred, target_names=names, output_dict=True, zero_division=0),
            classification_report(y, pred, target_names=names, zero_division=0))
