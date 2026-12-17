"""Benchmark charts and the final Markdown report (every number comes from the run)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils import df_to_markdown


def plot_model_comparison(summary: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Mean ± std bar charts for every metric and a training-time chart."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    data = summary.sort_values("average_precision_mean")
    metrics = [("average_precision", "PR-AUC (average precision)"), ("roc_auc", "ROC-AUC"), ("f1", "F1 @ 0.50"),
               ("recall", "Recall @ 0.50"), ("precision", "Precision @ 0.50"), ("accuracy", "Accuracy @ 0.50")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, (key, label) in zip(axes.ravel(), metrics):
        ax.barh(data["model"], data[f"{key}_mean"], xerr=data[f"{key}_std"], color="#4C72B0", capsize=3)
        ax.set(title=label, xlim=(0, 1))
    fig.suptitle("Model benchmark - stratified CV on the training split (mean ± std across folds)")
    fig.tight_layout()
    paths = [figures_dir / "model_comparison_metrics.png"]
    fig.savefig(paths[0], dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(data["model"], data["fit_time_s_mean"], xerr=data["fit_time_s_std"], color="#DD8452", capsize=3)
    axes[0].set(title="Training time per fold (s)", xlabel="seconds")
    axes[1].errorbar(data["fit_time_s_mean"], data["average_precision_mean"], yerr=data["average_precision_std"], fmt="o")
    for _, row in data.iterrows():
        axes[1].annotate(row["model"], (row["fit_time_s_mean"], row["average_precision_mean"]), fontsize=8,
                         xytext=(4, 4), textcoords="offset points")
    axes[1].set(title="Accuracy of ranking vs cost", xlabel="fit time per fold (s, log)", ylabel="PR-AUC", xscale="log")
    fig.tight_layout()
    paths.append(figures_dir / "model_comparison_time.png")
    fig.savefig(paths[1], dpi=140, bbox_inches="tight")
    plt.close(fig)
    return paths


def _fmt(row: pd.Series, key: str) -> str:
    return f"{row[f'{key}_mean']:.3f} ± {row[f'{key}_std']:.3f}"


def write_final_report(results: dict[str, Any], path: Path) -> Path:
    """Render ``final_report.md`` from the recorded results (nothing is hard-coded)."""
    r = results
    summary: pd.DataFrame = r["benchmark"]
    table = pd.DataFrame({
        "Rank": summary["rank"], "Model": summary["model"],
        "PR-AUC": [_fmt(row, "average_precision") for _, row in summary.iterrows()],
        "ROC-AUC": [_fmt(row, "roc_auc") for _, row in summary.iterrows()],
        "F1@0.5": [_fmt(row, "f1") for _, row in summary.iterrows()],
        "Recall@0.5": [_fmt(row, "recall") for _, row in summary.iterrows()],
        "Precision@0.5": [_fmt(row, "precision") for _, row in summary.iterrows()],
        "Fit s/fold": [f"{row['fit_time_s_mean']:.2f}" for _, row in summary.iterrows()],
    })
    final = r["test_metrics"]
    cal = r["calibration"]
    lines = [
        "# ChurnGuard AI - Run Report", "",
        f"*Generated {r['timestamp']} | mode `{r['mode']}` | seed {r['seed']} | dataset rows {r['n_rows']}*", "",
        "All values below were measured in this run. Re-run the pipeline to reproduce them.", "",
        "## 1. Data split", "",
        f"Train {r['split_sizes']['train']} / validation {r['split_sizes']['validation']} / test "
        f"{r['split_sizes']['test']} (stratified). The test split was scored only after the model, its "
        "hyper-parameters and the threshold were fixed using training-CV and validation data; the other threshold "
        "rules in section 7 are shown for transparency and played no part in the selection.", "",
        "## 2. Feature engineering decision", "",
        df_to_markdown(r["feature_comparison"][["feature_set", "model", "n_input_features", "average_precision_mean",
                                                 "roc_auc_mean", "f1_mean"]]), "",
        f"Mean AP gain from engineered features: **{r['feature_gain']:+.4f}** (paired standard error "
        f"{r['feature_gain_se']:.4f} across folds) -> **{'engineered' if r['use_engineered'] else 'baseline'} "
        f"features used**. " + ("The gain is within two standard errors, so it is **not distinguishable from "
                              "fold-to-fold noise**; the choice is a tie-break, not evidence of a real improvement."
                              if abs(r['feature_gain']) <= 2 * r['feature_gain_se'] else
                              "The gain exceeds two standard errors."), "",
        "## 3. Model benchmark (5-fold CV on the training split)", "", df_to_markdown(table), "",
        "## 4. Class-imbalance strategies", "", df_to_markdown(r["imbalance"][["model", "strategy", "average_precision_mean",
                                                                              "f1_mean", "recall_mean", "precision_mean"]]), "",
        "Chosen per model (simplest strategy within the AP tolerance): "
        + ", ".join(f"`{m}` -> `{s}`" for m, s in r["strategies"].items()), "",
        "## 5. Hyper-parameter optimization (Optuna, objective = CV average precision)", "",
        df_to_markdown(r["candidates"]), "",
        f"**Selected model: `{r['best_model']}`** - highest validation average precision among the tuned candidates. "
        + (f"Gap to runner-up `{r['runner_up']['model']}`: {r['runner_up']['difference']:+.4f} AP "
           f"(95% bootstrap CI {r['runner_up']['ci_low']:+.4f} to {r['runner_up']['ci_high']:+.4f}) - "
           + ("a distinguishable difference." if r['runner_up']['significant'] else
              "the interval includes zero, so the two models are **statistically indistinguishable** on this data.")
           if r.get('runner_up') else ""), "",
        "```json", r["best_params_json"], "```", "",
        "## 6. Threshold selection (validation data only)", "",
        df_to_markdown(r["threshold_summary"]), "",
        f"Selected rule: `{r['threshold_rule']}` -> threshold **{r['threshold']:.2f}**.", "",
        "## 7. Final held-out test performance", "",
        df_to_markdown(r["test_threshold_table"]), "",
        f"At the selected threshold ({r['threshold']:.2f}): TP={final['true_positives']}, TN={final['true_negatives']}, "
        f"FP={final['false_positives']}, FN={final['false_negatives']}; precision {final['precision']:.3f}, "
        f"recall {final['recall']:.3f}, F1 {final['f1']:.3f}, ROC-AUC {final['roc_auc']:.3f}, "
        f"PR-AUC {final['pr_auc_average_precision']:.3f}, accuracy {final['accuracy']:.3f}.", "",
        "## 8. Probability calibration", "",
        f"Test Brier score {cal['test']['brier_score']:.3f}, ECE {cal['test']['ece']:.3f} "
        f"(validation ECE {cal['validation']['ece']:.3f}).", "", r["calibration_verdict"], "",
        "## 9. Explainability", "", r["shap_note"], "",
        "## 10. Limitations", "",
        "- One public benchmark dataset; results do not guarantee performance on another company's customers.",
        "- Differences between top models are often within one CV standard deviation; treat the ranking as indicative.",
        "- Class-weighted models produce inflated probabilities; use the risk bands for ranking, not as literal probabilities "
        "unless calibration is verified.",
        "- SHAP shows associations inside the model, not causes of churn.", "",
        "## 11. Stage timings (seconds)", "", df_to_markdown(pd.DataFrame(
            [{"stage": k, "seconds": v} for k, v in r["timings"].items()]), float_digits=1), "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
