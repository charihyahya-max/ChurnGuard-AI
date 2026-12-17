"""End-to-end ChurnGuard AI training pipeline.

    python -m src.train --data data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv --mode fast

Stages: validate -> EDA -> split -> feature-set comparison -> benchmark -> imbalance study
-> Optuna tuning -> model selection (validation) -> threshold (validation) -> single
test-set evaluation -> calibration / learning curve -> SHAP -> artifacts and reports.

Leakage rules enforced here: the test split is only touched in ``_final_evaluation``;
all fitting (imputation, encoding, resampling, early stopping) happens on training data;
the model is chosen with CV + validation data; the threshold uses validation data only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src import __version__
from src.benchmark import (
    benchmark_models,
    choose_strategies,
    compare_feature_sets,
    compare_imbalance,
    decide_feature_set,
    make_cv,
)
from src.config import PROJECT_ROOT, artifact_paths, load_config, setup_logging
from src.data import SplitData, prepare_dataset, read_csv, save_splits, stratified_split
from src.eda import run_eda
from src.evaluation import (
    calibration_summary,
    classification_metrics,
    classification_report_dict,
    compare_thresholds,
    compute_learning_curve,
    paired_bootstrap_ap_difference,
    plot_calibration,
    plot_confusion_matrix,
    plot_f1_comparison,
    plot_learning_curve,
    plot_roc_pr,
    plot_threshold_curves,
)
from src.explainability import generate_explanations
from src.models import MODEL_NAMES, PipelineFactory
from src.optimization import TUNABLE_MODELS, optimize_model, plot_optimization
from src.reporting import plot_model_comparison, write_final_report
from src.utils import library_versions, save_json, set_global_seed
from src.validation import save_validation_report, validate_dataset

logger = logging.getLogger(__name__)


def resolve_path(path: str | Path) -> Path:
    """Absolute paths are kept; relative paths are resolved against the repository root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


@contextmanager
def stage(name: str, timings: dict[str, float]) -> Iterator[None]:
    """Log and time a pipeline stage."""
    logger.info("=== %s ===", name)
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = round(time.perf_counter() - start, 2)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _categorical_levels(X: pd.DataFrame) -> dict[str, list[str]]:
    """Levels seen in each *raw* text column of the training split (for input checks)."""
    from src.data import is_text_series

    levels: dict[str, list[str]] = {}
    for col in X.columns:
        if is_text_series(X[col]):
            levels[col] = sorted(str(v).strip() for v in X[col].dropna().unique())
    return levels


def _calibration_verdict(ece: float, mce: float, limit: float) -> str:
    if ece <= limit:
        return (f"Expected calibration error {ece:.3f} is within the configured tolerance ({limit:.2f}), so no "
                f"systematic miscalibration was detected on average. The largest single-bin gap is {mce:.3f}, "
                "however, and bins hold only a few dozen to a few hundred customers, so the estimate is noisy: "
                "inspect `calibration_curve_test.png` before treating individual outputs as literal probabilities, "
                "and re-check on new data.")
    return (f"Expected calibration error {ece:.3f} (max bin gap {mce:.3f}) exceeds the tolerance ({limit:.2f}): the probabilities are "
            "**not well calibrated** (typical for class-weighted/resampled models). Use the output for ranking "
            "customers and for the High/Medium/Low bands; do not read it as a literal churn probability "
            "unless a calibration step is added and verified.")


def _tune_candidates(
    cfg: dict[str, Any], factory: PipelineFactory, split: SplitData, benchmark: pd.DataFrame,
    strategies: dict[str, str], figures_dir: Path, metrics_dir: Path, seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Tune the top models on training data and score each on the validation split."""
    candidates: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    best_params_all: dict[str, Any] = {}
    for name in _top_models(benchmark, cfg["optimization"]["top_k"]):
        strategy = strategies.get(name, "class_weight")
        try:
            result = optimize_model(factory, name, strategy, split.X_train, split.y_train, cfg["optimization"], seed)
        except Exception as exc:  # noqa: BLE001 - one failing model must not kill the run
            logger.error("Optimization of %s failed and the model is skipped: %s", name, exc)
            continue
        result.trials.to_csv(metrics_dir / f"optuna_trials_{name}.csv", index=False)
        pd.Series(result.importances, name="importance").to_csv(metrics_dir / f"optuna_param_importance_{name}.csv")
        plot_optimization(result, figures_dir)
        best_params_all[name] = {"strategy": strategy, "best_cv_average_precision": result.best_cv_ap,
                                 "n_trials": result.n_trials, "n_pruned": result.n_pruned,
                                 "params": result.best_params}

        pipeline = factory.pipeline(name, result.best_params, strategy)
        start = time.perf_counter()
        pipeline.fit(split.X_train, split.y_train)
        fit_time = time.perf_counter() - start
        p_valid = pipeline.predict_proba(split.X_valid)[:, 1]
        candidates.append({
            "model": name, "strategy": strategy, "optuna_cv_ap": result.best_cv_ap,
            "validation_ap": float(average_precision_score(split.y_valid, p_valid)),
            "validation_roc_auc": float(roc_auc_score(split.y_valid, p_valid)),
            "n_trials": result.n_trials, "n_pruned": result.n_pruned, "final_fit_s": round(fit_time, 2),
        })
        fitted[name] = pipeline
        logger.info("Tuned %-20s CV AP=%.4f | validation AP=%.4f", name, result.best_cv_ap, candidates[-1]["validation_ap"])
    if not candidates:
        raise RuntimeError("No tuned candidate model is available.")
    save_json(best_params_all, metrics_dir / "optuna_best_params.json")
    return candidates, {"pipelines": fitted, "best_params": best_params_all}


def _top_models(benchmark: pd.DataFrame, k: int) -> list[str]:
    ranked = [m for m in benchmark["model"] if m in TUNABLE_MODELS]
    return ranked[: max(1, k)]


def run_pipeline(
    cfg: dict[str, Any], data_path: str | Path | None = None, output_dir: str | Path | None = None,
    skip_eda: bool = False, skip_shap: bool = False,
) -> dict[str, Any]:
    """Run the complete pipeline and return the collected results."""
    timings: dict[str, float] = {}
    seed = cfg["project"]["random_state"]
    set_global_seed(seed)
    paths = artifact_paths(cfg, output_dir).create()
    data_file = resolve_path(data_path or cfg["paths"]["raw_data"])
    target = cfg["data"]["target"]
    logger.info("ChurnGuard AI %s | mode=%s | seed=%s | artifacts -> %s", __version__, cfg["mode"], seed, paths.root)

    # 1. validate ---------------------------------------------------------------------------------
    with stage("1. data validation", timings):
        raw = read_csv(data_file)
        report = validate_dataset(raw, cfg)
        save_validation_report(report, paths.reports)
        report.raise_if_invalid()
        prepared = prepare_dataset(raw, cfg)
        logger.info("Target distribution: %s", prepared.y.value_counts(normalize=True).round(4).to_dict())

    # 2. EDA ----------------------------------------------------------------------------------------
    if not skip_eda:
        with stage("2. exploratory data analysis", timings):
            run_eda(prepared, cfg, paths.figures, paths.metrics)

    # 3. split ----------------------------------------------------------------------------------------
    with stage("3. stratified split", timings):
        split = stratified_split(prepared.X, prepared.y, cfg)
        save_splits(split, prepared.ids, resolve_path(cfg["paths"]["processed_dir"]), target)

    cv = make_cv(cfg["cv"]["n_splits"], seed)
    n_jobs, n_estimators = cfg["runtime"]["n_jobs"], cfg["runtime"]["n_estimators"]

    # 4. feature engineering comparison (training CV only) -----------------------------------------------
    with stage("4. feature-set comparison", timings):
        fe_cfg = cfg["feature_engineering"]
        feature_comparison = compare_feature_sets(
            split.X_train, split.y_train, cv, fe_cfg["reference_models"], seed, n_jobs, n_estimators)
        gain_decision, feature_gain, feature_gain_se = decide_feature_set(feature_comparison, fe_cfg["min_improvement"])
        use_engineered = {"auto": gain_decision, "on": True, "off": False}[fe_cfg["mode"]]
        feature_comparison = feature_comparison.assign(ap_folds=feature_comparison["ap_folds"].map(
            lambda v: ";".join(f"{x:.4f}" for x in v)))
        feature_comparison.drop(columns="ap_folds").to_csv(paths.metrics / "feature_set_comparison.csv", index=False)
        logger.info("Engineered features %s (mean AP gain %+.4f, paired SE %.4f, mode=%s)",
                    "ADOPTED" if use_engineered else "REJECTED", feature_gain, feature_gain_se, fe_cfg["mode"])

    factory = PipelineFactory(split.X_train, split.y_train, seed=seed, n_jobs=n_jobs,
                              n_estimators=n_estimators, use_engineered=use_engineered)

    # 5. benchmark ---------------------------------------------------------------------------------------------
    with stage("5. model benchmark", timings):
        names = [m for m in cfg["models"] if m in MODEL_NAMES]
        benchmark, fold_scores = benchmark_models(names, factory, split.X_train, split.y_train, cv)
        benchmark.to_csv(paths.metrics / "model_comparison.csv", index=False)
        fold_scores.to_csv(paths.metrics / "model_comparison_folds.csv", index=False)
        plot_model_comparison(benchmark, paths.figures)

    # 6. imbalance ------------------------------------------------------------------------------------------------
    with stage("6. class-imbalance study", timings):
        leaders = _top_models(benchmark, cfg["optimization"]["top_k"])
        imbalance = compare_imbalance(leaders, factory, split.X_train, split.y_train, cv,
                                      cfg["imbalance"]["strategies"])
        strategies = choose_strategies(imbalance, cfg["imbalance"]["tolerance"])
        imbalance.to_csv(paths.metrics / "imbalance_comparison.csv", index=False)
        logger.info("Chosen imbalance strategies: %s", strategies)

    # 7. optimization -------------------------------------------------------------------------------------------------
    with stage("7. hyper-parameter optimization", timings):
        candidate_rows, tuned = _tune_candidates(cfg, factory, split, benchmark, strategies,
                                                 paths.figures, paths.metrics, seed)
        candidates = pd.DataFrame(candidate_rows).sort_values(["validation_ap", "optuna_cv_ap"], ascending=False)
        candidates.to_csv(paths.metrics / "candidate_validation_scores.csv", index=False)

    # 8. selection + threshold (validation data only) ------------------------------------------------------------------
    with stage("8. model selection and threshold", timings):
        best_name = str(candidates.iloc[0]["model"])
        best_strategy = str(candidates.iloc[0]["strategy"])
        pipeline = tuned["pipelines"][best_name]
        best_params = tuned["best_params"][best_name]["params"]
        logger.info("Selected model: %s (%s) by validation average precision", best_name, best_strategy)
        p_valid = pipeline.predict_proba(split.X_valid)[:, 1]
        runner_up = None
        if len(candidates) > 1:
            other = tuned["pipelines"][str(candidates.iloc[1]["model"])]
            runner_up = {"model": str(candidates.iloc[1]["model"]), **paired_bootstrap_ap_difference(
                split.y_valid, p_valid, other.predict_proba(split.X_valid)[:, 1], seed=seed)}
            logger.info("Validation AP gap %s vs %s: %+.4f (95%% bootstrap CI %+.4f..%+.4f) -> %s", best_name,
                        runner_up["model"], runner_up["difference"], runner_up["ci_low"], runner_up["ci_high"],
                        "distinguishable" if runner_up["significant"] else "NOT distinguishable from noise")
        thresholds = compare_thresholds(split.y_valid, p_valid, cfg)
        selected = thresholds["selected_threshold"]
        thresholds["table"].to_csv(paths.metrics / "threshold_grid_validation.csv", index=False)
        plot_threshold_curves(thresholds["table"], thresholds["candidates"], thresholds["selected_name"],
                              paths.figures / "threshold_tradeoffs_validation.png")
        cost_fn, cost_fp = cfg["threshold"]["cost_false_negative"], cfg["threshold"]["cost_false_positive"]
        threshold_summary = pd.DataFrame([
            {"rule": name, "threshold": thr, **{k: m[k] for k in ("precision", "recall", "f1", "flagged_share")},
             "expected_cost": cost_fn * m["false_negatives"] + cost_fp * m["false_positives"]}
            for (name, thr), m in zip(thresholds["candidates"].items(), thresholds["validation_metrics"].values())
        ])
        threshold_summary.to_csv(paths.metrics / "threshold_comparison_validation.csv", index=False)

    # 9. final evaluation (the ONLY use of the test split) ---------------------------------------------------------------
    with stage("9. final test evaluation", timings):
        p_test = pipeline.predict_proba(split.X_test)[:, 1]
        test_by_rule = {name: classification_metrics(split.y_test, p_test, thr)
                        for name, thr in thresholds["candidates"].items()}
        test_metrics = test_by_rule[thresholds["selected_name"]]
        test_threshold_table = pd.DataFrame([
            {"rule": name, "selected": name == thresholds["selected_name"], "threshold": m["threshold"],
             "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "accuracy": m["accuracy"],
             "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc_average_precision"],
             "tp": m["true_positives"], "fp": m["false_positives"], "fn": m["false_negatives"],
             "tn": m["true_negatives"]} for name, m in test_by_rule.items()])
        test_threshold_table.to_csv(paths.metrics / "test_metrics_by_threshold_rule.csv", index=False)

        report_dict, report_text = classification_report_dict(split.y_test, p_test, selected)
        (paths.reports / "classification_report_test.txt").write_text(report_text, encoding="utf-8")
        save_json(report_dict, paths.metrics / "classification_report_test.json")
        title = f"{best_name} (test set)"
        plot_confusion_matrix(split.y_test, p_test, selected, paths.figures / "confusion_matrix_test.png", title)
        plot_roc_pr(split.y_test, p_test, selected, paths.figures / "roc_curve_test.png",
                    paths.figures / "precision_recall_curve_test.png", title)
        plot_f1_comparison({n: test_by_rule[n] for n in test_by_rule}, thresholds["selected_name"], benchmark,
                           paths.figures / "f1_comparison.png")

        n_bins = cfg["calibration"]["n_bins"]
        cal_valid = calibration_summary(split.y_valid, p_valid, n_bins)
        cal_test = calibration_summary(split.y_test, p_test, n_bins)
        plot_calibration(split.y_test, p_test, n_bins, paths.figures / "calibration_curve_test.png",
                         f"Calibration - {best_name} (test)")
        cal_test["bins"].to_csv(paths.metrics / "calibration_bins_test.csv", index=False)
        verdict = _calibration_verdict(cal_test["ece"], cal_test["mce"], cfg["calibration"]["ece_warning_level"])
        logger.info(verdict)
        calibration = {"validation": {k: v for k, v in cal_valid.items() if k != "bins"},
                       "test": {k: v for k, v in cal_test.items() if k != "bins"}}

        pd.DataFrame({"y_true": split.y_test.to_numpy(), "churn_probability": p_test,
                      "predicted_churn": (p_test >= selected).astype(int)}).to_csv(
            paths.metrics / "test_predictions.csv", index=False)
        flat = pd.DataFrame([{"split": "test", "threshold_rule": thresholds["selected_name"], **test_metrics}])
        flat.to_csv(paths.metrics / "final_metrics.csv", index=False)
        save_json({"model": best_name, "threshold_rule": thresholds["selected_name"], "test": test_metrics,
                   "test_by_threshold_rule": test_by_rule, "validation_by_threshold_rule": thresholds["validation_metrics"],
                   "calibration": calibration, "calibration_verdict": verdict},
                  paths.metrics / "final_metrics.json")
        logger.info("TEST @%.2f | precision %.3f recall %.3f F1 %.3f ROC-AUC %.3f PR-AUC %.3f | TP=%s FP=%s FN=%s TN=%s",
                    selected, test_metrics["precision"], test_metrics["recall"], test_metrics["f1"],
                    test_metrics["roc_auc"], test_metrics["pr_auc_average_precision"], test_metrics["true_positives"],
                    test_metrics["false_positives"], test_metrics["false_negatives"], test_metrics["true_negatives"])

    # 10. learning curve (training split only) ------------------------------------------------------------------------------
    lc_cfg = cfg["learning_curve"]
    if lc_cfg["enabled"]:
        with stage("10. learning curve", timings):
            curve = compute_learning_curve(factory.pipeline(best_name, best_params, best_strategy), split.X_train,
                                           split.y_train, lc_cfg["cv_splits"], lc_cfg["train_sizes"], seed)
            curve.to_csv(paths.metrics / "learning_curve.csv", index=False)
            plot_learning_curve(curve, paths.figures / "learning_curve.png", f"Learning curve - {best_name}")

    # 11. explainability -------------------------------------------------------------------------------------------------------------
    shap_note = "SHAP explanations were skipped for this run."
    shap_info: dict[str, Any] = {}
    if cfg["explainability"]["enabled"] and not skip_shap:
        with stage("11. SHAP explainability", timings):
            try:
                shap_info = generate_explanations(pipeline, split.X_train, split.X_test, best_name, cfg,
                                                  paths.figures, paths.metrics, paths.reports, seed)
                top = ", ".join(f"`{f['feature']}`" for f in shap_info["top_features"][:5])
                shap_note = (f"Explainer `{shap_info['explainer']}` ({shap_info['scale']} scale) on "
                             f"{shap_info['n_explained']} test customers. Most influential features: {top}. "
                             "See `artifacts/reports/shap_summary.md`. SHAP shows model associations, not causation.")
            except Exception as exc:  # noqa: BLE001 - explanations must not invalidate a trained model
                logger.error("SHAP generation failed: %s", exc)
                shap_note = f"SHAP generation failed in this run: {exc}"

    # 12. persist artifacts ------------------------------------------------------------------------------------------------------------------
    with stage("12. save artifacts", timings):
        _save_model_artifacts(cfg, paths, pipeline, best_name, best_strategy, best_params, thresholds, split, prepared,
                              data_file, use_engineered, test_metrics, calibration, seed, raw)
        results = {
            "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"), "mode": cfg["mode"], "seed": seed,
            "n_rows": int(len(prepared.X)), "split_sizes": split.sizes(), "feature_comparison": feature_comparison,
            "feature_gain": feature_gain, "feature_gain_se": feature_gain_se, "runner_up": runner_up,
            "use_engineered": use_engineered, "benchmark": benchmark,
            "imbalance": imbalance, "strategies": strategies, "candidates": candidates, "best_model": best_name,
            "best_params_json": json.dumps(best_params, indent=2, default=str),
            "threshold_summary": threshold_summary, "threshold_rule": thresholds["selected_name"], "threshold": selected,
            "test_threshold_table": test_threshold_table, "test_metrics": test_metrics, "calibration": calibration,
            "calibration_verdict": verdict, "shap_note": shap_note, "timings": timings,
        }
        write_final_report(results, paths.reports / "final_report.md")
        save_json({k: v for k, v in results.items() if not isinstance(v, pd.DataFrame)} | {
            "shap": shap_info, "total_seconds": round(sum(timings.values()), 1)}, paths.reports / "run_summary.json")
    logger.info("Pipeline finished in %.1f s. Report: %s", sum(timings.values()), paths.reports / "final_report.md")
    return results


def _save_model_artifacts(
    cfg: dict[str, Any], paths: Any, pipeline: Any, model_name: str, strategy: str, params: dict[str, Any],
    thresholds: dict[str, Any], split: SplitData, prepared: Any, data_file: Path, use_engineered: bool,
    test_metrics: dict[str, Any], calibration: dict[str, Any], seed: int, raw: pd.DataFrame,
) -> None:
    """Persist the fitted pipeline, preprocessing, threshold, metadata and configuration."""
    joblib.dump(pipeline, paths.models / "best_pipeline.joblib", compress=3)
    preprocessing = Pipeline([("features", pipeline.named_steps["features"]),
                              ("preprocess", pipeline.named_steps["preprocess"])])
    joblib.dump(preprocessing, paths.models / "preprocessing_pipeline.joblib", compress=3)

    feature_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    engineer = pipeline.named_steps["features"]
    numeric_inputs = [c for c in cfg["data"]["numeric_columns"] if c in prepared.X.columns]
    threshold_info = {
        "threshold": thresholds["selected_threshold"], "rule": thresholds["selected_name"],
        "candidates": thresholds["candidates"], "selected_on": "validation split only",
        "medium_fraction_of_threshold": cfg["threshold"]["medium_fraction_of_threshold"],
    }
    save_json(threshold_info, paths.models / "threshold.json")
    save_json({"raw_input_columns": list(prepared.X.columns), "model_input_features": feature_names,
               "engineered_features": engineer.get_engineered_feature_names()}, paths.models / "feature_names.json")
    save_json(cfg, paths.models / "training_config.json")
    save_json({
        "project": cfg["project"]["name"], "version": __version__,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_name": model_name, "imbalance_strategy": strategy, "best_params": params,
        "uses_engineered_features": use_engineered, "random_state": seed, "mode": cfg["mode"],
        "target": cfg["data"]["target"], "id_columns": cfg["data"]["id_columns"],
        "input_columns": list(prepared.X.columns), "numeric_input_columns": numeric_inputs,
        "categorical_levels": _categorical_levels(prepared.X),
        "transformed_feature_names": feature_names, "threshold": threshold_info,
        "split_sizes": split.sizes(),
        "dataset": {"file": data_file.name, "sha256": _sha256(data_file), "rows_raw": int(len(raw)),
                    "rows_used": int(len(prepared.X))},
        "test_metrics_at_selected_threshold": {k: test_metrics[k] for k in (
            "precision", "recall", "f1", "roc_auc", "pr_auc_average_precision", "accuracy")},
        "calibration_test": calibration["test"],
        "library_versions": library_versions(),
    }, paths.models / "model_metadata.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train, tune and evaluate ChurnGuard AI end to end.")
    parser.add_argument("--data", default=None, help="Path to the Telco churn CSV (default: config paths.raw_data).")
    parser.add_argument("--config", default=None, help="Path to a config YAML (default: ./config.yaml).")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast", help="Run mode (default: fast).")
    parser.add_argument("--seed", type=int, default=None, help="Override project.random_state.")
    parser.add_argument("--n-trials", type=int, default=None, help="Override Optuna trials per model.")
    parser.add_argument("--top-k", type=int, default=None, help="Override number of models to tune.")
    parser.add_argument("--n-jobs", type=int, default=None, help="Override runtime.n_jobs (default 1).")
    parser.add_argument("--output", default=None, help="Artifacts directory (default: ./artifacts).")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA figures.")
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP explanations.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    args = parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.seed is not None:
        overrides["project"] = {"random_state": args.seed}
    if args.n_trials is not None or args.top_k is not None:
        overrides["optimization"] = {k: v for k, v in (("n_trials", args.n_trials), ("top_k", args.top_k)) if v is not None}
    if args.n_jobs is not None:
        overrides["runtime"] = {"n_jobs": args.n_jobs}
    try:
        cfg = load_config(args.config, args.mode, overrides)
        paths = artifact_paths(cfg, args.output).create()
        setup_logging(paths.reports / "pipeline.log")
        run_pipeline(cfg, args.data, args.output, skip_eda=args.skip_eda, skip_shap=args.skip_shap)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:  # includes DataValidationError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
