"""Reproducible Optuna hyperparameter optimization (training data only).

The objective is mean *average precision* across stratified CV folds. For gradient
boosting libraries, early stopping is done on an inner validation slice carved out of
each fold's training part, so the fold's held-out part never influences the number of
trees. The mean best iteration of the winning trial becomes the final ``n_estimators``.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.models import BOOSTERS, DEFAULT_PARAMS, NEEDS_SCALING, PipelineFactory, make_sampler
from src.preprocessing import build_preprocessing_pipeline

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MAX_BOOSTING_ROUNDS = 2000
TUNABLE_MODELS = (
    "LogisticRegression", "DecisionTree", "RandomForest", "ExtraTrees",
    "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost",
)


@dataclass
class OptimizationResult:
    """Outcome of one Optuna study."""

    model: str
    strategy: str
    best_params: dict[str, Any]
    best_cv_ap: float
    n_trials: int
    n_complete: int
    n_pruned: int
    trials: pd.DataFrame
    importances: dict[str, float] = field(default_factory=dict)


def suggest_params(name: str, trial: Any) -> dict[str, Any]:
    """Search space for each algorithm (tree-count handled via early stopping/defaults)."""
    if name == "LogisticRegression":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    if name == "DecisionTree":
        return {"max_depth": trial.suggest_int("max_depth", 2, 12),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True)}
    if name == "RandomForest":
        return {"max_depth": trial.suggest_int("max_depth", 3, 16),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5])}
    if name == "ExtraTrees":
        return {"max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5])}
    if name == "HistGradientBoosting":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 64),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
                # built-in early stopping on an internal validation slice of the training data
                "max_iter": 1000, "early_stopping": True, "validation_fraction": 0.15, "n_iter_no_change": 20}
    if name == "XGBoost":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 30.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.0, 2.0)}
    if name == "LightGBM":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 4, 64),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True)}
    if name == "CatBoost":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "depth": trial.suggest_int("depth", 3, 8),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 3.0)}
    raise ValueError(f"No search space defined for {name!r}; tunable: {TUNABLE_MODELS}")


class _KeyRecorder:
    """Records which parameters a search space tunes (used to enqueue the defaults)."""

    def __init__(self, defaults: dict[str, Any]):
        self.defaults = defaults
        self.keys: list[str] = []

    def _take(self, name: str, fallback: Any) -> Any:
        self.keys.append(name)
        return self.defaults.get(name, fallback)

    def suggest_float(self, name, low, *_, **__):
        return self._take(name, low)

    def suggest_int(self, name, low, *_, **__):
        return self._take(name, low)

    def suggest_categorical(self, name, choices):
        return self._take(name, choices[0])


def default_trial_params(name: str) -> dict[str, Any]:
    """Default parameters restricted to the searched keys (the first, enqueued trial)."""
    recorder = _KeyRecorder(DEFAULT_PARAMS[name])
    suggest_params(name, recorder)
    return {k: DEFAULT_PARAMS[name][k] for k in recorder.keys if k in DEFAULT_PARAMS[name]}


def _fit_with_early_stopping(name: str, est: Any, X_fit: np.ndarray, y_fit: np.ndarray,
                             X_es: np.ndarray, y_es: np.ndarray, rounds: int) -> int:
    """Fit a booster with early stopping; return the number of trees actually kept."""
    if name == "XGBoost":
        est.set_params(n_estimators=MAX_BOOSTING_ROUNDS, early_stopping_rounds=rounds)
        est.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
        return int(est.best_iteration) + 1
    if name == "LightGBM":
        est.set_params(n_estimators=MAX_BOOSTING_ROUNDS)
        with warnings.catch_warnings():  # LightGBM >=4.7 deprecates ``eval_set`` in favour of eval_X/eval_y
            warnings.filterwarnings("ignore", message=".*eval_set.*")
            est.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], eval_metric="average_precision",
                    callbacks=[lgb.early_stopping(rounds, verbose=False)])
        return max(int(est.best_iteration_), 1)
    est.set_params(n_estimators=MAX_BOOSTING_ROUNDS, early_stopping_rounds=rounds)  # CatBoost
    est.fit(X_fit, y_fit, eval_set=(X_es, y_es), verbose=False)
    return int(est.get_best_iteration()) + 1


def evaluate_params(
    factory: PipelineFactory, name: str, params: dict[str, Any], strategy: str,
    X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold, opt_cfg: dict[str, Any],
    trial: optuna.Trial | None = None,
) -> tuple[float, float | None]:
    """Mean CV average precision for one parameter set (+ mean best iteration for boosters).

    Preprocessing, resampling and early stopping are all fitted on fold-training data only.
    """
    scores: list[float] = []
    best_iterations: list[int] = []
    for step, (train_idx, valid_idx) in enumerate(cv.split(X, y)):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[valid_idx], y.iloc[valid_idx]
        prep = build_preprocessing_pipeline(factory.numeric, factory.categorical,
                                            factory.use_engineered, scale=name in NEEDS_SCALING)
        estimator = factory.estimator(name, params, strategy)
        sampler = make_sampler(strategy, factory.seed)

        if name in BOOSTERS:
            X_fit, X_es, y_fit, y_es = train_test_split(
                X_tr, y_tr, test_size=opt_cfg["early_stopping_fraction"],
                random_state=factory.seed, stratify=y_tr)
        else:
            X_fit, y_fit, X_es, y_es = X_tr, y_tr, None, None

        Xt_fit = prep.fit_transform(X_fit, y_fit)
        y_fit_arr = y_fit.to_numpy()
        if sampler is not None:
            Xt_fit, y_fit_arr = sampler.fit_resample(Xt_fit, y_fit_arr)
        if name in BOOSTERS:
            best_iterations.append(_fit_with_early_stopping(
                name, estimator, Xt_fit, y_fit_arr, prep.transform(X_es), y_es.to_numpy(),
                opt_cfg["early_stopping_rounds"]))
        else:
            estimator.fit(Xt_fit, y_fit_arr)

        probabilities = estimator.predict_proba(prep.transform(X_va))[:, 1]
        scores.append(float(average_precision_score(y_va, probabilities)))
        if trial is not None:
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(scores)), (float(np.mean(best_iterations)) if best_iterations else None)


def optimize_model(
    factory: PipelineFactory, name: str, strategy: str, X: pd.DataFrame, y: pd.Series,
    opt_cfg: dict[str, Any], seed: int,
) -> OptimizationResult:
    """Run one reproducible Optuna study maximising CV average precision."""
    cv = StratifiedKFold(n_splits=opt_cfg["cv_splits"], shuffle=True, random_state=seed)
    study = optuna.create_study(
        direction="maximize", study_name=f"{name}-{strategy}",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
    )
    study.enqueue_trial(default_trial_params(name))  # tuned result is never worse than defaults

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(name, trial)
        score, best_iteration = evaluate_params(factory, name, params, strategy, X, y, cv, opt_cfg, trial)
        if best_iteration is not None:
            trial.set_user_attr("mean_best_iteration", best_iteration)
        return score

    logger.info("Optuna: %s (%s) - %s trials, %s-fold CV, objective=average precision",
                name, strategy, opt_cfg["n_trials"], opt_cfg["cv_splits"])
    study.optimize(objective, n_trials=opt_cfg["n_trials"], timeout=opt_cfg.get("timeout_seconds"),
                   gc_after_trial=True, show_progress_bar=False)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise RuntimeError(f"Optuna finished without a completed trial for {name}.")
    best = study.best_trial
    best_params = {**best.params}
    if name == "HistGradientBoosting":
        best_params.update({"max_iter": 1000, "early_stopping": True, "validation_fraction": 0.15,
                            "n_iter_no_change": 20})
    if name in BOOSTERS:
        mean_it = best.user_attrs.get("mean_best_iteration", factory.n_estimators)
        best_params["n_estimators"] = int(max(30, round(mean_it * 1.1)))  # slightly more data in final fit

    try:
        importances = optuna.importance.get_param_importances(study)
    except Exception as exc:  # noqa: BLE001 - needs >=2 completed trials with varying params
        logger.warning("Parameter importance unavailable for %s: %s", name, exc)
        importances = {}

    logger.info("Optuna %s best CV AP=%.4f (%s complete, %s pruned)", name, best.value, len(complete),
                sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials))
    return OptimizationResult(
        model=name, strategy=strategy, best_params=best_params, best_cv_ap=float(best.value),
        n_trials=len(study.trials), n_complete=len(complete),
        n_pruned=sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        trials=study.trials_dataframe(), importances=dict(importances),
    )


def plot_optimization(result: OptimizationResult, figures_dir: str | Path) -> list[Path]:
    """Save optimization-history and parameter-importance charts for one study."""
    folder = Path(figures_dir)
    folder.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    done = result.trials[result.trials["state"] == "COMPLETE"]
    if not done.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(done["number"], done["value"], label="trial", color="#4C72B0")
        ax.plot(done["number"], done["value"].cummax(), color="#C44E52", label="best so far")
        ax.set(xlabel="Trial", ylabel="CV average precision",
               title=f"Optuna history - {result.model} ({result.strategy})")
        ax.legend()
        fig.tight_layout()
        path = folder / f"optuna_history_{result.model}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        saved.append(path)

    if result.importances:
        names = list(result.importances)[::-1]
        fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(names) + 1)))
        ax.barh(names, [result.importances[n] for n in names], color="#55A868")
        ax.set(xlabel="Relative importance", title=f"Hyperparameter importance - {result.model}")
        fig.tight_layout()
        path = folder / f"optuna_param_importance_{result.model}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        saved.append(path)
    return saved
