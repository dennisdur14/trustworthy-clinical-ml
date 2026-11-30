"""Dimensionality reduction (PCA): for modelling, for visualisation, and for
spotting *unfamiliar* patients the model was never trained on.

Unfamiliar-case detection uses two classic statistics from process
monitoring on a PCA model of the training data:
* Hotelling's T²: how extreme a patient is *within* the usual patterns
  (distance in principal-component space, scaled by each component's variance);
* Q / SPE (squared prediction error): how much of the patient is *outside*
  those patterns (reconstruction error).
A patient above the 99th calibration percentile on either is flagged. For
such patients the model's error rate is unknown, so the safe action is to
abstain and defer to a clinician.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from . import config
from .features import make_preprocessor
from .models import grouped_cv, make_logreg


def pca_variance(df: pd.DataFrame, max_components: int = 60) -> pd.DataFrame:
    """Explained variance per component on standardised, one-hot-encoded features."""
    num, cat = config.get_feature_lists()
    Z = make_preprocessor(num, cat, scale=True).fit_transform(df[num + cat])
    pca = PCA(n_components=min(max_components, Z.shape[1]), random_state=config.RANDOM_STATE).fit(Z)
    return pd.DataFrame(
        {
            "component": np.arange(1, pca.n_components_ + 1),
            "explained": pca.explained_variance_ratio_,
            "cumulative": np.cumsum(pca.explained_variance_ratio_),
        }
    )


def pca_embedding(df: pd.DataFrame, n: int = 3000, random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """2-D PCA projection of a sample of patients, for plotting."""
    num, cat = config.get_feature_lists()
    sample = df.sample(min(n, len(df)), random_state=random_state)
    pre = make_preprocessor(num, cat, scale=True).fit(df[num + cat])
    Z = PCA(n_components=2, random_state=random_state).fit(pre.transform(df[num + cat])).transform(pre.transform(sample[num + cat]))
    out = sample[[config.TARGET, "age_group", "race", "admission_source"]].copy()
    out["pc1"], out["pc2"] = Z[:, 0], Z[:, 1]
    return out.reset_index(drop=True)


def pca_logreg_curve(df: pd.DataFrame, components=(2, 5, 10, 20, 40, 80), n_splits: int = 5) -> pd.DataFrame:
    """Grouped-CV AUROC of logistic regression on the first k principal components."""
    num, cat = config.get_feature_lists()
    rows = []
    for k in components:
        pipe = Pipeline(
            [
                ("preprocess", make_preprocessor(num, cat, scale=True)),
                ("pca", PCA(n_components=k, random_state=config.RANDOM_STATE)),
                ("model", make_logreg(C=1.0)),
            ]
        )
        scores = cross_val_score(pipe, df[num + cat], df[config.TARGET], groups=df[config.GROUP_COL],
                                 cv=grouped_cv(n_splits), scoring="roc_auc")  # fmt: skip
        rows.append({"components": k, "auroc_mean": scores.mean(), "auroc_sd": scores.std()})
    full = Pipeline([("preprocess", make_preprocessor(num, cat, scale=True)), ("model", make_logreg(C=1.0))])
    scores = cross_val_score(full, df[num + cat], df[config.TARGET], groups=df[config.GROUP_COL], cv=grouped_cv(n_splits), scoring="roc_auc")
    rows.append({"components": "all features (no PCA)", "auroc_mean": scores.mean(), "auroc_sd": scores.std()})
    return pd.DataFrame(rows)


class UnfamiliarityDetector:
    """Flag patients unlike the training population (PCA T² and Q statistics)."""

    def __init__(self, variance: float = 0.9, flag_quantile: float = 0.99):
        self.variance = variance
        self.flag_quantile = flag_quantile

    def fit(self, train: pd.DataFrame, calib: pd.DataFrame) -> "UnfamiliarityDetector":
        self.numeric_, self.categorical_ = config.get_feature_lists()
        cols = self.numeric_ + self.categorical_
        self.pre_ = make_preprocessor(self.numeric_, self.categorical_, scale=True).fit(train[cols])
        self.pca_ = PCA(n_components=self.variance, random_state=config.RANDOM_STATE).fit(self.pre_.transform(train[cols]))
        t2, q = self._stats(calib)
        self.t2_ref_, self.q_ref_ = np.sort(t2), np.sort(q)
        self.t2_cut_ = float(np.quantile(t2, self.flag_quantile))
        self.q_cut_ = float(np.quantile(q, self.flag_quantile))
        return self

    def _stats(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Z = np.asarray(self.pre_.transform(df[self.numeric_ + self.categorical_]), dtype=float)
        scores = self.pca_.transform(Z)
        t2 = np.sum(scores**2 / self.pca_.explained_variance_, axis=1)
        q = np.sum((Z - self.pca_.inverse_transform(scores)) ** 2, axis=1)
        return t2, q

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        t2, q = self._stats(df)
        t2_pct = np.searchsorted(self.t2_ref_, t2, side="right") / len(self.t2_ref_)
        q_pct = np.searchsorted(self.q_ref_, q, side="right") / len(self.q_ref_)
        return pd.DataFrame(
            {
                "t2": t2,
                "q": q,
                "t2_pct": t2_pct,
                "q_pct": q_pct,
                "unfamiliarity": np.maximum(t2_pct, q_pct),
                "unfamiliar": (t2 > self.t2_cut_) | (q > self.q_cut_),
            },
            index=df.index,
        )

    @property
    def n_components(self) -> int:
        return int(self.pca_.n_components_)
