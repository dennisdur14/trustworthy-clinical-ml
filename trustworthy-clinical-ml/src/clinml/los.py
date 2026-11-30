"""Regression task: predict length of stay (days) at the time of admission.

Why: bed managers and discharge planners want an early estimate of how long a
patient will stay. Prediction time is *admission*, which rules out every
variable recorded during the stay (lab tests ordered, medications given,
procedures done, diagnoses coded at discharge). Those variables are strongly
correlated with length of stay *because* they accumulate during it. Using
them is a textbook case of leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from mapie.regression import SplitConformalRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from . import config
from .features import make_preprocessor

TARGET = "time_in_hospital"

# Known when the patient is admitted.
ADMISSION_NUMERIC = ["age_years", "number_outpatient", "number_emergency", "number_inpatient", "n_visits_prior_year"]
ADMISSION_CATEGORICAL = ["gender", "admission_type", "admission_source", "medical_specialty", "diag_1_cat"]
# Recorded during or at the end of the stay: leak the target.
IN_STAY_NUMERIC = ["num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses", "n_meds_changed"]
IN_STAY_CATEGORICAL = ["discharge_disposition", "A1Cresult", "max_glu_serum", "med_change", "diag_2_cat", "diag_3_cat"]


def feature_lists(include_in_stay: bool = False) -> tuple[list[str], list[str]]:
    num, cat = list(ADMISSION_NUMERIC), list(ADMISSION_CATEGORICAL)
    if include_in_stay:
        num += IN_STAY_NUMERIC
        cat += IN_STAY_CATEGORICAL
    return num, cat


def make_regressor(name: str = "xgboost", include_in_stay: bool = False) -> Pipeline:
    num, cat = feature_lists(include_in_stay)
    if name == "baseline":
        est = DummyRegressor(strategy="mean")
    elif name == "ridge":
        est = Ridge(alpha=10.0)
    elif name == "xgboost":
        est = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.7,
                           min_child_weight=10, reg_lambda=5.0, tree_method="hist", n_jobs=-1,
                           random_state=config.RANDOM_STATE)  # fmt: skip
    else:
        raise ValueError(name)
    return Pipeline([("preprocess", make_preprocessor(num, cat, scale=name != "xgboost")), ("model", est)])


def regression_metrics(y, pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
    }


def compare_models(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Baseline vs ridge vs XGBoost, admission-time features vs leaky in-stay features."""
    rows = []
    for include in (False, True):
        num, cat = feature_lists(include)
        for name in ("baseline", "ridge", "xgboost"):
            if include and name == "baseline":
                continue
            pipe = make_regressor(name, include).fit(train[num + cat], train[TARGET])
            pred = pipe.predict(test[num + cat])
            rows.append({"model": name, "features": "admission + in-stay (leaky)" if include else "admission only",
                         **regression_metrics(test[TARGET], pred)})  # fmt: skip
    return pd.DataFrame(rows)


def conformal_intervals(model: Pipeline, calib: pd.DataFrame, test: pd.DataFrame, confidence_level: float = 0.9,
                        score: str = "absolute") -> pd.DataFrame:  # fmt: skip
    """Split-conformal prediction intervals for length of stay (MAPIE).

    * "absolute": the same width for everyone (prediction ± q);
    * "gamma": width proportional to the prediction (long predicted stays get
      wider intervals). This adapts better to skewed targets.
    """
    num, cat = feature_lists(False)
    mapie = SplitConformalRegressor(estimator=model, confidence_level=confidence_level, conformity_score=score, prefit=True)
    mapie.conformalize(calib[num + cat], calib[TARGET])
    pred, pis = mapie.predict_interval(test[num + cat])
    lo = np.maximum(pis[:, 0, 0], 1)  # a stay is at least 1 day
    hi = np.minimum(pis[:, 1, 0], 14)  # the dataset caps stays at 14 days
    y = test[TARGET].to_numpy()
    return pd.DataFrame({"y": y, "pred": pred, "lower": lo, "upper": hi, "covered": (y >= lo) & (y <= hi), "width": hi - lo})


def coverage_by_stay(intervals: pd.DataFrame) -> pd.DataFrame:
    """Marginal coverage can hide poor coverage of long stays, the ones planners care about."""
    bins = pd.cut(intervals["y"], [0, 2, 4, 7, 14], labels=["1-2 days", "3-4 days", "5-7 days", "8-14 days"])
    return (
        intervals.assign(stay=bins)
        .groupby("stay", observed=True)
        .agg(n=("y", "size"), coverage=("covered", "mean"), mean_width=("width", "mean"))
        .reset_index()
    )
