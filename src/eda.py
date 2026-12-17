"""Exploratory data analysis: summary tables and figures saved to ``artifacts/figures``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data import PreparedData, is_text_series
from src.utils import save_json

logger = logging.getLogger(__name__)
PALETTE = {0: "#4C72B0", 1: "#C44E52"}
sns.set_theme(style="whitegrid", context="notebook")


def _save(fig: plt.Figure, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _frame(prepared: PreparedData, target: str) -> pd.DataFrame:
    frame = prepared.X.copy()
    frame[target] = prepared.y.to_numpy()
    return frame


def run_eda(prepared: PreparedData, cfg: dict[str, Any], figures_dir: Path, metrics_dir: Path) -> dict[str, Any]:
    """Create every EDA figure/table and return a dict of paths and headline statistics.

    EDA is descriptive only; nothing computed here feeds into model fitting, so running it
    on the full dataset does not leak information into the models.
    """
    target = cfg["data"]["target"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    df = _frame(prepared, target)
    numeric = [c for c in df.columns if c != target and not is_text_series(df[c]) and df[c].nunique() > 2]
    categorical = [c for c in df.columns if c != target and (is_text_series(df[c]) or df[c].nunique() <= 2)]
    figures: dict[str, str] = {}

    # Churn distribution -----------------------------------------------------------------
    counts = df[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    bars = ax.bar(["Stays (0)", "Churns (1)"], counts.values, color=[PALETTE[0], PALETTE[1]])
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value}\n({value / len(df):.1%})", ha="center", va="bottom")
    ax.set(ylabel="Customers", title="Churn distribution", ylim=(0, counts.max() * 1.18))
    figures["churn_distribution"] = _save(fig, figures_dir / "eda_churn_distribution.png")

    # Numerical distributions ---------------------------------------------------------------
    fig, axes = plt.subplots(1, len(numeric), figsize=(5 * len(numeric), 4), squeeze=False)
    for ax, col in zip(axes[0], numeric):
        sns.histplot(data=df, x=col, hue=target, bins=30, kde=True, palette=PALETTE, ax=ax, element="step")
        ax.set_title(f"{col} by churn")
    figures["numerical_distributions"] = _save(fig, figures_dir / "eda_numerical_distributions.png")

    fig, axes = plt.subplots(1, len(numeric), figsize=(4.2 * len(numeric), 4), squeeze=False)
    for ax, col in zip(axes[0], numeric):
        sns.boxplot(data=df, x=target, y=col, hue=target, palette=PALETTE, ax=ax, legend=False)
        ax.set_title(f"{col} (outlier view)")
    figures["numerical_boxplots"] = _save(fig, figures_dir / "eda_numerical_boxplots.png")

    # Categorical distributions (churn rate by level) -----------------------------------------
    n_cols = 4
    n_rows = int(np.ceil(len(categorical) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.6 * n_rows), squeeze=False)
    rate_tables = {}
    for ax, col in zip(axes.ravel(), categorical):
        rate = df.groupby(col)[target].agg(["mean", "count"]).sort_values("mean", ascending=False)
        rate_tables[col] = rate
        sns.barplot(x=rate["mean"].values, y=rate.index.astype(str), color="#C44E52", ax=ax)
        ax.axvline(df[target].mean(), ls="--", color="black", lw=1)
        ax.set(title=col, xlabel="churn rate", ylabel="", xlim=(0, 1))
    for ax in axes.ravel()[len(categorical):]:
        ax.axis("off")
    fig.suptitle("Churn rate by categorical level (dashed = overall rate)", y=1.0)
    figures["categorical_distributions"] = _save(fig, figures_dir / "eda_categorical_churn_rates.png")
    pd.concat({c: t for c, t in rate_tables.items()}, names=["feature", "level"]).rename(
        columns={"mean": "churn_rate"}).to_csv(metrics_dir / "eda_churn_rate_by_category.csv")

    # Correlation heatmap (numeric + binary-encoded features + target) ---------------------------
    encoded = pd.get_dummies(df.drop(columns=[target]), drop_first=True, dtype=float)
    encoded[target] = df[target].astype(float)
    corr = encoded.corr(numeric_only=True)
    target_corr = corr[target].drop(target).sort_values(key=np.abs, ascending=False)
    top = target_corr.head(15).index.tolist() + [target]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr.loc[top, top], cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation heatmap - 15 features most correlated with churn")
    figures["correlation_heatmap"] = _save(fig, figures_dir / "eda_correlation_heatmap.png")
    target_corr.rename("pearson_with_churn").to_csv(metrics_dir / "eda_target_correlations.csv")

    # Tenure analysis ----------------------------------------------------------------------------
    tenure_group = pd.cut(df["tenure"], [-1, 12, 24, 48, np.inf], labels=["0-12m", "13-24m", "25-48m", "49m+"])
    group_rate = df.groupby(tenure_group, observed=True)[target].agg(["mean", "count"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    sns.kdeplot(data=df, x="tenure", hue=target, fill=True, palette=PALETTE, common_norm=False, ax=axes[0])
    axes[0].set_title("Tenure density by churn")
    axes[1].bar(group_rate.index.astype(str), group_rate["mean"], color="#C44E52")
    axes[1].set(title="Churn rate by tenure group", ylabel="churn rate", ylim=(0, 1))
    by_month = df.groupby("tenure")[target].mean().rolling(6, min_periods=1).mean()
    axes[2].plot(by_month.index, by_month.values, color="#C44E52")
    axes[2].set(title="Churn rate by tenure month (6-month rolling mean)", xlabel="tenure (months)", ylabel="churn rate")
    figures["tenure_analysis"] = _save(fig, figures_dir / "eda_tenure_analysis.png")

    # Monthly charges analysis ------------------------------------------------------------------------
    bins = pd.qcut(df["MonthlyCharges"], 8, duplicates="drop")
    charge_rate = df.groupby(bins, observed=True)[target].mean()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    sns.kdeplot(data=df, x="MonthlyCharges", hue=target, fill=True, palette=PALETTE, common_norm=False, ax=axes[0])
    axes[0].set_title("Monthly charges density by churn")
    axes[1].bar(range(len(charge_rate)), charge_rate.values, color="#C44E52")
    axes[1].set_xticks(range(len(charge_rate)))
    axes[1].set_xticklabels([f"{iv.left:.0f}-{iv.right:.0f}" for iv in charge_rate.index], rotation=45)
    axes[1].set(title="Churn rate by monthly-charge octile", ylabel="churn rate", ylim=(0, 1))
    sns.scatterplot(data=df.sample(min(2000, len(df)), random_state=0), x="tenure", y="MonthlyCharges", hue=target,
                    palette=PALETTE, alpha=0.5, ax=axes[2])
    axes[2].set_title("Tenure vs monthly charges")
    figures["monthly_charges_analysis"] = _save(fig, figures_dir / "eda_monthly_charges_analysis.png")

    # Contract analysis ---------------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    contract_rate = df.groupby("Contract")[target].agg(["mean", "count"]).sort_values("mean", ascending=False)
    axes[0].bar(contract_rate.index, contract_rate["mean"], color="#C44E52")
    for i, (rate, n) in enumerate(zip(contract_rate["mean"], contract_rate["count"])):
        axes[0].text(i, rate + 0.01, f"{rate:.1%}\n(n={n})", ha="center")
    axes[0].set(title="Churn rate by contract type", ylabel="churn rate", ylim=(0, 0.6))
    pivot = df.pivot_table(index="Contract", columns="InternetService", values=target, aggfunc="mean")
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Reds", ax=axes[1])
    axes[1].set_title("Churn rate: contract x internet service")
    sns.boxplot(data=df, x="Contract", y="MonthlyCharges", hue=target, palette=PALETTE, ax=axes[2])
    axes[2].set_title("Monthly charges by contract and churn")
    figures["contract_analysis"] = _save(fig, figures_dir / "eda_contract_analysis.png")

    summary = {
        "n_rows": int(len(df)),
        "churn_rate": float(df[target].mean()),
        "numeric_summary": df[numeric].describe().T.round(3).reset_index().rename(columns={"index": "feature"}).to_dict("records"),
        "top_target_correlations": target_corr.head(10).round(4).to_dict(),
        "churn_rate_by_contract": contract_rate["mean"].round(4).to_dict(),
        "churn_rate_by_tenure_group": group_rate["mean"].round(4).rename(index=str).to_dict(),
        "figures": figures,
    }
    save_json(summary, metrics_dir / "eda_summary.json")
    logger.info("EDA complete: %s figures saved to %s", len(figures), figures_dir)
    return summary
