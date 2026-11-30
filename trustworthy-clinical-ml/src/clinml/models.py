"""Model zoo, patient-grouped cross-validation, and hyperparameter tuning.

Every model is a full sklearn Pipeline (preprocessing + estimator), so
cross-validation refits the preprocessing inside each fold and the folds
never share patients (StratifiedGroupKFold).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config
from .features import make_preprocessor

_SKLEARN_VERSION = tuple(int(p) for p in sklearn.__version__.split(".")[:2])

MODEL_NAMES = {
    "dummy": "Prevalence baseline",
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}


def make_logreg(C: float = 1.0, l1_ratio: float = 0.0, max_iter: int = 2000, **kwargs) -> LogisticRegression:
    """Regularised logistic regression that works on old and new scikit-learn.

    `l1_ratio=0` -> ridge (L2), `1` -> lasso (L1), in between -> elastic net.
    Smaller `C` = stronger regularisation. (scikit-learn 1.8 deprecated the
    `penalty` argument in favour of `l1_ratio`; this wrapper hides that.)
    """
    solver = "lbfgs" if l1_ratio == 0 else "saga"
    if _SKLEARN_VERSION >= (1, 8):
        return LogisticRegression(C=C, l1_ratio=l1_ratio, solver=solver, max_iter=max_iter, **kwargs)
    penalty = "l2" if l1_ratio == 0 else ("l1" if l1_ratio == 1 else "elasticnet")
    extra = {"l1_ratio": l1_ratio} if penalty == "elasticnet" else {}
    return LogisticRegression(C=C, penalty=penalty, solver=solver, max_iter=max_iter, **extra, **kwargs)


def make_estimator(name: str, params: dict[str, Any] | None = None, random_state: int = config.RANDOM_STATE):
    params = dict(params or {})
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return make_logreg(C=params.pop("C", config.DEFAULT_LOGREG_C), **params)
    if name == "random_forest":
        defaults = {"n_estimators": 300, "min_samples_leaf": 20, "max_features": "sqrt", "n_jobs": -1}
        return RandomForestClassifier(**{**defaults, **params}, random_state=random_state)
    if name == "xgboost":
        defaults = {**config.DEFAULT_XGB_PARAMS, "tree_method": "hist", "eval_metric": "logloss", "n_jobs": -1}
        return XGBClassifier(**{**defaults, **params}, random_state=random_state)
    raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_NAMES)}")


def make_pipeline(
    name: str,
    params: dict[str, Any] | None = None,
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
    include_sensitive: bool = False,
) -> Pipeline:
    """Preprocessing + estimator. Tree models skip scaling so SHAP shows raw units."""
    if numeric is None or categorical is None:
        num, cat = config.get_feature_lists(include_sensitive)
        numeric, categorical = numeric or num, categorical or cat
    scale = name in ("logreg", "dummy")
    return Pipeline(
        [
            ("preprocess", make_preprocessor(numeric, categorical, scale=scale)),
            ("model", make_estimator(name, params)),
        ]
    )


def grouped_cv(n_splits: int = 5, random_state: int = config.RANDOM_STATE) -> StratifiedGroupKFold:
    """Folds that keep each patient's encounters together and balance the label."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def cross_validate_grouped(
    pipeline: Pipeline,
    df: pd.DataFrame,
    features: list[str] | None = None,
    n_splits: int = 5,
    scoring=("roc_auc", "average_precision", "neg_brier_score"),
) -> pd.DataFrame:
    """Patient-grouped CV; returns one row per fold."""
    features = features or _all_features()
    res = cross_validate(
        pipeline,
        df[features],
        df[config.TARGET],
        groups=df[config.GROUP_COL],
        cv=grouped_cv(n_splits),
        scoring=list(scoring),
        n_jobs=1,
        return_train_score=True,
    )
    out = pd.DataFrame(res)
    out.index.name = "fold"
    return out


# Search spaces for RandomizedSearchCV (parameter names target the pipeline).
PARAM_DISTRIBUTIONS = {
    "logreg": {"model__C": loguniform(1e-3, 10)},
    "xgboost": {
        "model__n_estimators": randint(150, 700),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": loguniform(1, 50),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.4, 0.6),
        "model__reg_lambda": loguniform(0.1, 20),
        "model__reg_alpha": loguniform(1e-3, 5),
    },
    "random_forest": {
        "model__n_estimators": randint(200, 500),
        "model__min_samples_leaf": randint(5, 80),
        "model__max_features": uniform(0.1, 0.5),
    },
}


def tune(
    name: str,
    df: pd.DataFrame,
    n_iter: int = 20,
    n_splits: int = 5,
    scoring: str = "roc_auc",
    random_state: int = config.RANDOM_STATE,
    n_jobs: int = 1,
    verbose: int = 0,
) -> RandomizedSearchCV:
    """Randomised hyperparameter search with patient-grouped CV.

    Tune on the *training split only*; the calibration and test splits stay
    untouched, or the reported test score is optimistically biased.
    """
    features = _all_features()
    search = RandomizedSearchCV(
        make_pipeline(name),
        PARAM_DISTRIBUTIONS[name],
        n_iter=n_iter,
        scoring={"roc_auc": "roc_auc", "average_precision": "average_precision", "brier": "neg_brier_score"},
        refit=scoring,
        cv=grouped_cv(n_splits, random_state),
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
        return_train_score=True,
    )
    t0 = time.time()
    search.fit(df[features], df[config.TARGET], groups=df[config.GROUP_COL])
    search.elapsed_seconds_ = time.time() - t0
    return search


def search_results(search: RandomizedSearchCV) -> pd.DataFrame:
    """Tidy table of a search: params, mean/SD CV score, train-CV gap (overfitting)."""
    res = pd.DataFrame(search.cv_results_)
    param_cols = [c for c in res.columns if c.startswith("param_")]
    keep = param_cols + [
        "mean_test_roc_auc", "std_test_roc_auc", "mean_train_roc_auc",
        "mean_test_average_precision", "mean_test_brier", "mean_fit_time",
    ]  # fmt: skip
    out = res[keep].rename(columns=lambda c: c.replace("param_model__", ""))
    out["overfit_gap"] = out["mean_train_roc_auc"] - out["mean_test_roc_auc"]
    return out.sort_values("mean_test_roc_auc", ascending=False).reset_index(drop=True)


def fit_model(name: str, train: pd.DataFrame, params: dict | None = None, include_sensitive: bool = False) -> Pipeline:
    num, cat = config.get_feature_lists(include_sensitive)
    pipe = make_pipeline(name, params, include_sensitive=include_sensitive)
    pipe.fit(train[num + cat], train[config.TARGET])
    return pipe


def predict_risk(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Predicted probability of 30-day readmission."""
    cols = list(pipeline.named_steps["preprocess"].feature_names_in_)
    return pipeline.predict_proba(df[cols])[:, 1]


def _all_features(include_sensitive: bool = False) -> list[str]:
    num, cat = config.get_feature_lists(include_sensitive)
    return num + cat
