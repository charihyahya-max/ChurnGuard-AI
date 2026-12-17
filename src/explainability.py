"""SHAP explainability for the final pipeline (tree, linear and model-agnostic models).

SHAP values describe how the *fitted model* uses its inputs. They indicate association
inside the model, **not causation**: a feature that raises predicted churn risk is not
proven to be a cause of churn, and changing it is not guaranteed to change behaviour.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

TREE_TYPES = (XGBClassifier, LGBMClassifier, CatBoostClassifier, RandomForestClassifier,
              ExtraTreesClassifier, DecisionTreeClassifier)
LOG_ODDS_TYPES = (XGBClassifier, LGBMClassifier, CatBoostClassifier, LogisticRegression)


def transform_for_model(pipeline: Any, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Apply the fitted feature + preprocessing steps (never the resampler/model)."""
    features = pipeline.named_steps["features"].transform(X)
    preprocess = pipeline.named_steps["preprocess"]
    return np.asarray(preprocess.transform(features), dtype=float), list(preprocess.get_feature_names_out())


def _positive_class(values: Any) -> np.ndarray:
    """Normalise SHAP outputs (list per class / 3-D array / 2-D array) to (n, features)."""
    if isinstance(values, list):
        return np.asarray(values[-1])
    arr = np.asarray(values)
    return arr[:, :, -1] if arr.ndim == 3 else arr


def _scalar_base(expected: Any) -> float:
    arr = np.atleast_1d(np.asarray(expected, dtype=float))
    return float(arr[-1])


def compute_shap_values(pipeline: Any, X_background: np.ndarray, X_explain: np.ndarray
                        ) -> tuple[np.ndarray, float, str, str]:
    """Return (values, base value, explainer name, output scale) for the positive class."""
    model = pipeline.named_steps["model"]
    if isinstance(model, DummyClassifier):
        raise ValueError("The Dummy baseline has no meaningful explanation.")
    if isinstance(model, TREE_TYPES):
        explainer = shap.TreeExplainer(model)
        values = _positive_class(explainer.shap_values(X_explain))
        scale = "log-odds" if isinstance(model, LOG_ODDS_TYPES) else "probability"
        return values, _scalar_base(explainer.expected_value), "TreeExplainer", scale
    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, X_background)
        return (_positive_class(explainer.shap_values(X_explain)), _scalar_base(explainer.expected_value),
                "LinearExplainer", "log-odds")
    # Model-agnostic fallback (e.g. HistGradientBoosting is not supported by TreeExplainer).
    explainer = shap.Explainer(lambda data: model.predict_proba(data)[:, 1], X_background,
                               algorithm="permutation")
    explanation = explainer(X_explain, max_evals=2 * X_explain.shape[1] + 1)
    return np.asarray(explanation.values), float(np.mean(explanation.base_values)), "PermutationExplainer", "probability"


def global_importance(values: np.ndarray, X: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Mean |SHAP| per feature with the direction of its relationship to risk.

    Direction is the sign of the correlation between feature value and SHAP value:
    for one-hot features, "present" raises/lowers risk; for numeric features, higher
    values raise/lower risk. Mixed means no consistent monotonic relationship.
    """
    rows = []
    for j, name in enumerate(names):
        col, shap_col = X[:, j], values[:, j]
        corr = float(np.corrcoef(col, shap_col)[0, 1]) if col.std() > 0 and shap_col.std() > 0 else 0.0
        direction = "raises risk when higher/present" if corr > 0.15 else (
            "lowers risk when higher/present" if corr < -0.15 else "mixed / non-monotonic")
        rows.append({"feature": name, "mean_abs_shap": float(np.abs(shap_col).mean()),
                     "mean_shap": float(shap_col.mean()), "value_shap_correlation": corr,
                     "direction": direction})
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def _save_current(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    return path


def generate_explanations(
    pipeline: Any, X_background_raw: pd.DataFrame, X_sample_raw: pd.DataFrame,
    model_name: str, cfg: dict[str, Any], figures_dir: Path, metrics_dir: Path, reports_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Produce all SHAP artefacts: importance, summary, beeswarm, local explanations, report."""
    ex_cfg = cfg["explainability"]
    background = X_background_raw.sample(n=min(ex_cfg["background_size"], len(X_background_raw)), random_state=seed)
    sample = X_sample_raw.sample(n=min(ex_cfg["sample_size"], len(X_sample_raw)), random_state=seed)
    X_bg, names = transform_for_model(pipeline, background)
    X_ex, _ = transform_for_model(pipeline, sample)

    values, base, explainer_name, scale = compute_shap_values(pipeline, X_bg, X_ex)
    logger.info("SHAP: %s on %s rows (%s scale)", explainer_name, len(sample), scale)
    top_n = ex_cfg["top_n"]
    rng = np.random.default_rng(seed)
    importance = global_importance(values, X_ex, names)
    importance.to_csv(metrics_dir / "shap_global_importance.csv", index=False)

    # Global importance (bar) and beeswarm summary.
    plt.figure(figsize=(8, 6))
    shap.summary_plot(values, X_ex, feature_names=names, plot_type="bar", max_display=top_n, show=False, rng=rng)
    plt.title(f"Global feature importance (mean |SHAP|, {scale}) - {model_name}")
    paths = {"importance_bar": _save_current(figures_dir / "shap_global_importance.png")}
    plt.figure(figsize=(8, 7))
    shap.summary_plot(values, X_ex, feature_names=names, max_display=top_n, show=False, rng=rng)
    plt.title(f"SHAP beeswarm - {model_name}")
    paths["beeswarm"] = _save_current(figures_dir / "shap_beeswarm.png")
    plt.figure(figsize=(8, 7))
    shap.summary_plot(values, X_ex, feature_names=names, max_display=top_n, show=False, plot_type="violin", rng=rng)
    plt.title(f"SHAP summary (violin) - {model_name}")
    paths["summary"] = _save_current(figures_dir / "shap_summary.png")

    # Individual explanations: highest- and lowest-risk customers in the explained sample.
    risk_scores = pipeline.predict_proba(sample)[:, 1]
    cases = {"highest_risk": int(np.argmax(risk_scores)), "lowest_risk": int(np.argmin(risk_scores))}
    local_rows = []
    for case, i in cases.items():
        explanation = shap.Explanation(values=values[i], base_values=base, data=X_ex[i], feature_names=names)
        plt.figure(figsize=(8, 6))
        shap.plots.waterfall(explanation, max_display=12, show=False)
        paths[f"waterfall_{case}"] = _save_current(figures_dir / f"shap_waterfall_{case}.png")
        order = np.argsort(-np.abs(values[i]))[:top_n]
        for rank, j in enumerate(order, start=1):
            local_rows.append({
                "case": case, "predicted_churn_probability": float(risk_scores[i]), "rank": rank,
                "feature": names[j], "feature_value_transformed": float(X_ex[i, j]),
                "shap_value": float(values[i, j]),
                "effect": "increases churn risk" if values[i, j] > 0 else "decreases churn risk",
            })
    pd.DataFrame(local_rows).to_csv(metrics_dir / "shap_local_explanations.csv", index=False)

    # Collinearity check: SHAP/coefficients split credit between strongly related inputs.
    top_idx = [names.index(f) for f in importance.head(top_n)["feature"]]
    corr = np.corrcoef(X_ex[:, top_idx], rowvar=False)
    pairs = [(names[top_idx[a]], names[top_idx[b]], float(corr[a, b]))
             for a in range(len(top_idx)) for b in range(a + 1, len(top_idx))
             if np.isfinite(corr[a, b]) and abs(corr[a, b]) >= 0.8]
    pairs.sort(key=lambda t: -abs(t[2]))
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "correlation"]).to_csv(
        metrics_dir / "shap_collinear_feature_pairs.csv", index=False)

    # Plain-language summary.
    raises = importance[importance["direction"].str.startswith("raises")].head(5)["feature"].tolist()
    lowers = importance[importance["direction"].str.startswith("lowers")].head(5)["feature"].tolist()
    lines = [
        f"# SHAP explanation summary - {model_name}", "",
        f"Explainer: `{explainer_name}`; values are on the **{scale}** scale; computed on {len(sample)} "
        "held-out customers. Local explanations are saved in `artifacts/metrics/shap_local_explanations.csv`.", "",
        "## Most influential features (mean |SHAP|)",
        *[f"{i}. `{r.feature}` - {r.mean_abs_shap:.4f} ({r.direction})"
          for i, r in enumerate(importance.head(top_n).itertuples(), start=1)], "",
        "## Features that most consistently raise predicted churn risk (when higher/present)",
        *([f"- `{f}`" for f in raises] or ["- none identified"]), "",
        "## Features that most consistently lower predicted churn risk (when higher/present)",
        *([f"- `{f}`" for f in lowers] or ["- none identified"]), "",
        "## Collinear features: read their directions jointly, not one by one", "",
        *([f"- `{a}` and `{b}` (correlation {c:+.2f})" for a, b, c in pairs[:10]]
          or ["- no strongly correlated pairs (|r| >= 0.8) among the top features"]), "",
        "When inputs are strongly correlated the model splits their effect arbitrarily, so an individual "
        "direction label above (for example a price feature that appears to *lower* risk) can contradict the "
        "raw association seen in the EDA. Interpret such groups together and compare with "
        "`artifacts/metrics/eda_target_correlations.csv` before drawing business conclusions.", "",
        "## Caveat", "",
        "SHAP values describe what the fitted model relies on. They are **associations, not causal effects**: "
        "e.g. month-to-month contracts being linked to higher risk does not prove that changing a "
        "contract type would reduce churn. Correlated features (e.g. TotalCharges, tenure and "
        "avg_monthly_spend) share credit in ways that depend on the model.",
    ]
    (reports_dir / "shap_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"explainer": explainer_name, "scale": scale, "n_explained": int(len(sample)),
            "top_features": importance.head(top_n)[["feature", "mean_abs_shap", "direction"]].to_dict("records"),
            "figures": {k: str(v) for k, v in paths.items()}}
