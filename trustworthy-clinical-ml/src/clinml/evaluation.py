"""Evaluation for clinical risk models: discrimination, calibration, clinical utility.

A single AUROC is not enough for a clinical model. This module also covers:
* uncertainty: bootstrap CIs that resample *patients*, not rows;
* calibration: whether a predicted 30% risk means 30% of patients are readmitted;
* operating points: sensitivity, PPV, and alert burden at a chosen threshold;
* clinical utility: decision-curve analysis (net benefit).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

EPS = 1e-6

# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #


def auroc(y, p) -> float:
    """Rank-based (Mann-Whitney) AUROC; fast enough for thousands of bootstraps."""
    y = np.asarray(y)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(p)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc(y, p) -> float:
    y = np.asarray(y)
    if y.sum() == 0:
        return np.nan
    return float(average_precision_score(y, p))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def observed_expected(y, p) -> float:
    """O/E ratio. 1 = calibrated in the large; >1 = model under-predicts risk."""
    return float(np.sum(y) / max(np.sum(p), EPS))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _irls(X, y, offset=None, n_iter=100, tol=1e-9):
    """Tiny Newton-Raphson logistic regression (supports an offset)."""
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    offset = np.zeros(len(y)) if offset is None else offset
    for _ in range(n_iter):
        mu = 1 / (1 + np.exp(-(X @ beta + offset)))
        w = mu * (1 - mu)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-10 * np.eye(X.shape[1]), X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def calibration_intercept_slope(y, p) -> tuple[float, float]:
    """Logistic recalibration (Van Calster et al., 2019).

    * intercept (calibration-in-the-large, slope fixed at 1): 0 is ideal;
      negative = risks systematically too high.
    * slope: 1 is ideal; <1 = predictions too extreme (overfitting),
      >1 = too modest.
    """
    y = np.asarray(y, dtype=float)
    lp = _logit(p)
    intercept = _irls(np.ones((len(y), 1)), y, offset=lp)[0]
    if np.std(lp) < 1e-8:  # constant predictions: slope is undefined
        return float(intercept), float("nan")
    slope = _irls(np.column_stack([np.ones(len(y)), lp]), y)[1]
    return float(intercept), float(slope)


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """ECE with equal-frequency bins: weighted |observed - predicted| per bin."""
    table = calibration_table(y, p, n_bins=n_bins)
    return float(np.sum(table["n"] * np.abs(table["observed"] - table["predicted"])) / table["n"].sum())


def threshold_metrics(y, p, threshold: float) -> dict[str, float]:
    """Confusion-matrix metrics at one operating point."""
    y = np.asarray(y).astype(bool)
    flag = np.asarray(p) >= threshold
    tp = int(np.sum(flag & y))
    fp = int(np.sum(flag & ~y))
    fn = int(np.sum(~flag & y))
    tn = int(np.sum(~flag & ~y))
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "alert_rate": float(np.mean(flag)),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "number_needed_to_evaluate": 1 / ppv if ppv and ppv > 0 else np.nan,
    }  # fmt: skip


def classification_metrics(y, p, threshold: float | None = None) -> dict[str, float]:
    """Discrimination + calibration summary (and operating point if given)."""
    y = np.asarray(y)
    p = np.asarray(p)
    intercept, slope = calibration_intercept_slope(y, p)
    out = {
        "n": len(y),
        "prevalence": float(np.mean(y)),
        "mean_predicted": float(np.mean(p)),
        "auroc": auroc(y, p),
        "auprc": auprc(y, p),
        "brier": brier(y, p),
        "brier_skill": 1 - brier(y, p) / max(brier(y, np.full_like(p, y.mean(), dtype=float)), EPS),
        "o_e_ratio": observed_expected(y, p),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "ece": expected_calibration_error(y, p),
    }
    if threshold is not None:
        out.update(threshold_metrics(y, p, threshold))
    return out


# --------------------------------------------------------------------------- #
# Curves
# --------------------------------------------------------------------------- #


def wilson_interval(k, n, alpha: float = 0.05):
    """Wilson score interval for a binomial proportion (vectorised)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = norm.ppf(1 - alpha / 2)
    phat = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def calibration_table(y, p, n_bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    """Reliability-diagram data: mean predicted vs observed rate per bin (+95% CI)."""
    y = np.asarray(y)
    p = np.asarray(p)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    df = pd.DataFrame({"bin": bins, "y": y, "p": p})
    table = df.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"), k=("y", "sum"))
    lo, hi = wilson_interval(table["k"], table["n"])
    table["ci_low"], table["ci_high"] = lo, hi
    return table.reset_index(drop=True)


def roc_points(y, p, max_points: int = 250) -> pd.DataFrame:
    fpr, tpr, thr = roc_curve(y, p)
    df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": np.clip(thr, 0, 1)})
    return _thin(df, max_points)


def pr_points(y, p, max_points: int = 250) -> pd.DataFrame:
    precision, recall, thr = precision_recall_curve(y, p)
    df = pd.DataFrame({"recall": recall[:-1], "precision": precision[:-1], "threshold": thr})
    return _thin(df, max_points)


def _thin(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if len(df) <= max_points:
        return df.reset_index(drop=True)
    idx = np.unique(np.linspace(0, len(df) - 1, max_points).round().astype(int))
    return df.iloc[idx].reset_index(drop=True)


def threshold_curve(y, p, thresholds=None) -> pd.DataFrame:
    thresholds = np.linspace(0.02, 0.6, 59) if thresholds is None else thresholds
    return pd.DataFrame([threshold_metrics(y, p, t) for t in thresholds])


def threshold_for_alert_rate(p, alert_rate: float) -> float:
    """Threshold that flags the top `alert_rate` fraction of patients."""
    return float(np.quantile(np.asarray(p), 1 - alert_rate))


def threshold_for_sensitivity(y, p, target: float) -> float:
    """Highest threshold whose sensitivity is at least `target`."""
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[max(k, 0)])


def net_benefit_curve(y, p, thresholds=None) -> pd.DataFrame:
    """Decision-curve analysis (Vickers & Elkin, 2006).

    Net benefit = TP/n - FP/n * pt/(1-pt): the true positives found, with each
    false positive charged at the odds of the threshold probability pt. A model
    is only useful at thresholds where it beats both "treat all" and
    "treat none".
    """
    y = np.asarray(y)
    p = np.asarray(p)
    thresholds = np.linspace(0.02, 0.5, 49) if thresholds is None else thresholds
    n = len(y)
    prev = y.mean()
    rows = []
    for t in thresholds:
        flag = p >= t
        tp = np.sum(flag & (y == 1))
        fp = np.sum(flag & (y == 0))
        w = t / (1 - t)
        rows.append(
            {
                "threshold": t,
                "model": tp / n - fp / n * w,
                "treat_all": prev - (1 - prev) * w,
                "treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Bootstrap confidence intervals (patient-level)
# --------------------------------------------------------------------------- #

DEFAULT_METRICS: dict[str, Callable] = {
    "auroc": auroc,
    "auprc": auprc,
    "brier": brier,
    "o_e_ratio": observed_expected,
}


class ClusterBootstrap:
    """Draw bootstrap samples by resampling clusters (patients) with replacement.

    Encounters from the same patient are correlated; resampling rows instead
    of patients makes confidence intervals too narrow.
    """

    def __init__(self, clusters=None, n: int | None = None):
        if clusters is None:
            self.n = int(n)
            self.codes = None
            return
        codes, _ = pd.factorize(np.asarray(clusters))
        self.n = len(codes)
        self.order = np.argsort(codes, kind="stable")
        self.counts = np.bincount(codes)
        self.starts = np.concatenate([[0], np.cumsum(self.counts)[:-1]])
        self.codes = codes

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        if self.codes is None:
            return rng.integers(0, self.n, self.n)
        k = len(self.counts)
        drawn = rng.integers(0, k, k)
        lens = self.counts[drawn]
        offsets = np.repeat(self.starts[drawn] - (np.cumsum(lens) - lens), lens)
        return self.order[np.arange(lens.sum()) + offsets]


def bootstrap_metrics(
    y,
    p,
    metrics: dict[str, Callable] | None = None,
    clusters=None,
    n_boot: int = 500,
    alpha: float = 0.05,
    random_state: int = 0,
) -> pd.DataFrame:
    """Point estimate + percentile CI for each metric."""
    y = np.asarray(y)
    p = np.asarray(p)
    metrics = metrics or DEFAULT_METRICS
    sampler = ClusterBootstrap(clusters, n=len(y))
    rng = np.random.default_rng(random_state)
    draws = {name: [] for name in metrics}
    for _ in range(n_boot):
        idx = sampler.sample(rng)
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max():
            continue
        for name, fn in metrics.items():
            draws[name].append(fn(yb, pb))
    rows = []
    for name, fn in metrics.items():
        values = np.asarray(draws[name], dtype=float)
        values = values[~np.isnan(values)]
        lo, hi = (np.quantile(values, [alpha / 2, 1 - alpha / 2]) if len(values) else (np.nan, np.nan))
        rows.append({"metric": name, "estimate": fn(y, p), "ci_low": lo, "ci_high": hi, "n_boot": len(values)})
    return pd.DataFrame(rows)


def compare_models(
    y,
    predictions: dict[str, np.ndarray],
    clusters=None,
    n_boot: int = 500,
    random_state: int = 0,
) -> pd.DataFrame:
    """Bootstrap table for several models evaluated on the same patients."""
    frames = []
    for name, p in predictions.items():
        res = bootstrap_metrics(y, p, clusters=clusters, n_boot=n_boot, random_state=random_state)
        res.insert(0, "model", name)
        frames.append(res)
    return pd.concat(frames, ignore_index=True)


def paired_auroc_difference(y, p_a, p_b, clusters=None, n_boot: int = 1000, random_state: int = 0) -> dict:
    """Is model A really better than B? Bootstrap the *paired* AUROC difference."""
    y = np.asarray(y)
    sampler = ClusterBootstrap(clusters, n=len(y))
    rng = np.random.default_rng(random_state)
    diffs = []
    for _ in range(n_boot):
        idx = sampler.sample(rng)
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(auroc(y[idx], p_a[idx]) - auroc(y[idx], p_b[idx]))
    diffs = np.asarray(diffs)
    return {
        "difference": auroc(y, p_a) - auroc(y, p_b),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "p_value_two_sided": float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))),
    }
