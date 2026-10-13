"""Tabular models (logistic regression, random forest, XGBoost, LightGBM), all capped at 2 CPU threads,
and a small Optuna study that tunes the boosters on a temporal validation split."""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from amlgraph.metrics import average_precision

THREADS = 2
TABULAR = ["Logistic regression", "Random forest", "XGBoost", "LightGBM"]

# Settings from Weber et al. (2019): scikit-learn defaults for LR, 50 trees with 50 features per split for RF.
RF_PAPER = {"n_estimators": 50, "max_features": 50}
XGB_DEFAULT = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6}
LGB_DEFAULT = {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 31}


def make_model(name: str, params: dict | None = None, seed: int = 0, scale: bool = True):
    """A fresh scikit-learn compatible classifier.

    ``scale=False`` gives an unscaled logistic regression with only ``params`` set (paper reproduction).
    """
    params = dict(params or {})
    if name == "Logistic regression":
        if not scale:
            return LogisticRegression(**params)
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **params))
    if name == "Random forest":
        return RandomForestClassifier(**{**RF_PAPER, **params}, n_jobs=THREADS, random_state=seed)
    if name == "XGBoost":
        return xgb.XGBClassifier(**{**XGB_DEFAULT, **params}, tree_method="hist", n_jobs=THREADS, random_state=seed,
                                 eval_metric="logloss")
    if name == "LightGBM":
        return lgb.LGBMClassifier(**{**LGB_DEFAULT, **params}, num_threads=THREADS, random_state=seed, verbose=-1)
    raise ValueError(f"unknown model {name}")


def fit_predict(name: str, x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, params: dict | None = None,
                seed: int = 0, scale: bool = True) -> tuple[object, np.ndarray]:
    """Fit on (x_train, y_train) and return the model and its illicit probabilities on ``x_eval``."""
    model = make_model(name, params, seed, scale)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # unscaled LR convergence warnings (reproduction) and feature-name notices
        model.fit(x_train, y_train)
        return model, model.predict_proba(x_eval)[:, 1]


def _space(trial: optuna.Trial, name: str) -> dict:
    if name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
    raise ValueError(f"no search space for {name}")


def tune(name: str, x_fit: np.ndarray, y_fit: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, n_trials: int,
         seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Optuna TPE search maximising validation average precision; returns the best params and every trial."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = _space(trial, name)
        _, p = fit_predict(name, x_fit, y_fit, x_val, params, seed)
        return average_precision(y_val == 1, p)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    if name == "LightGBM":
        best["subsample_freq"] = 1
    trials = study.trials_dataframe(attrs=("number", "value", "params", "duration"))
    trials["duration"] = trials["duration"].dt.total_seconds()
    trials.insert(0, "model", name)
    return best, trials.rename(columns={"value": "val_ap"})
