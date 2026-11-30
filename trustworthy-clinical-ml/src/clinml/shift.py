"""Distribution shift: simulate deployment conditions and detect drift.

A model validated on one population is deployed into another: a different
hospital, a later year, a new lab system. Performance can degrade without any
error message. This module provides:

* `simulate_shift`: realistic perturbations of a held-out set
  (case-mix, label, measurement, and data-pipeline shifts);
* `evaluate_under_shift`: how discrimination, calibration, and alert burden
  change;
* label-free monitoring: PSI and KS/chi-square drift tests per feature, plus
  a domain classifier that tries to tell reference data from deployment data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config
from . import evaluation as ev
from .models import make_pipeline

SCENARIOS = {
    "none": "No shift (held-out data from the same hospitals)",
    "older_population": "Case-mix shift: a hospital serving an older population",
    "higher_acuity": "Case-mix shift: a tertiary centre with more prior admissions",
    "label_shift": "Label shift: readmission becomes more common (e.g. flu season, policy change)",
    "lab_ordering": "Measurement shift: new order sets add more lab tests per stay",
    "coding_change": "Documentation shift: diagnoses coded less specifically (EHR migration)",
    "a1c_feed_broken": "Data-pipeline failure: HbA1c results stop arriving from the lab interface",
    "elective_center": "Natural subpopulation: an elective / referral-only hospital",
}


def simulate_shift(df: pd.DataFrame, scenario: str, severity: float = 1.0, random_state: int = 0) -> pd.DataFrame:
    """Return a perturbed copy of `df`. `severity` is roughly 0 (none) .. 2 (extreme)."""
    rng = np.random.default_rng(random_state)
    out = df.copy()
    n = len(out)

    def _resample(weights):
        w = np.asarray(weights, dtype=float)
        idx = rng.choice(n, size=n, replace=True, p=w / w.sum())
        return out.iloc[idx].reset_index(drop=True)

    if scenario == "none" or severity == 0:
        return out
    if scenario == "older_population":
        z = (out["age_years"] - out["age_years"].mean()) / out["age_years"].std()
        return _resample(np.exp(severity * z))
    if scenario == "higher_acuity":
        acuity = np.log1p(out["number_inpatient"] + out["number_emergency"])
        z = (acuity - acuity.mean()) / acuity.std()
        return _resample(np.exp(severity * z))
    if scenario == "label_shift":
        # P(X | Y) unchanged, P(Y) increases: odds of readmission x (1 + severity)
        y = out[config.TARGET].to_numpy()
        return _resample(np.where(y == 1, 1 + severity, 1.0))
    if scenario == "lab_ordering":
        factor = 1 + 0.5 * severity
        out["num_lab_procedures"] = np.round(out["num_lab_procedures"] * factor).astype(int)
        out["num_medications"] = np.round(out["num_medications"] * (1 + 0.2 * severity)).astype(int)
        return out
    if scenario == "coding_change":
        frac = min(0.45 * severity, 0.95)
        for c in ("diag_1_cat", "diag_2_cat", "diag_3_cat"):
            mask = rng.random(n) < frac
            out.loc[mask, c] = "Symptoms/ill-defined"
        mask = rng.random(n) < frac
        out.loc[mask, "medical_specialty"] = "Missing"
        out.loc[rng.random(n) < frac * 0.5, "number_diagnoses"] = 9  # field capped by new system
        return out
    if scenario == "a1c_feed_broken":
        frac = min(0.5 * severity, 1.0)
        mask = rng.random(n) < frac
        out.loc[mask, "A1Cresult"] = "Not measured"
        out.loc[mask, "max_glu_serum"] = "Not measured"
        return out
    if scenario == "elective_center":
        mask = (out["admission_type"] == "Elective") | (out["admission_source"] == "Referral")
        return out.loc[mask].reset_index(drop=True)
    raise ValueError(f"Unknown scenario '{scenario}'. Options: {list(SCENARIOS)}")


def evaluate_under_shift(y_ref, p_ref, y_new, p_new, threshold: float) -> pd.DataFrame:
    """Side-by-side metrics: reference vs shifted deployment data."""
    keys = ["auroc", "auprc", "brier", "o_e_ratio", "calibration_slope", "prevalence", "mean_predicted",
            "alert_rate", "sensitivity", "ppv"]  # fmt: skip
    ref = ev.classification_metrics(y_ref, p_ref, threshold)
    new = ev.classification_metrics(y_new, p_new, threshold)
    rows = [{"metric": k, "reference": ref[k], "deployment": new[k], "change": new[k] - ref[k]} for k in keys]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Label-free drift detection
# --------------------------------------------------------------------------- #


def psi(reference, current, bins: int = 10, categorical: bool | None = None) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate, >0.25 major."""
    ref = pd.Series(reference).reset_index(drop=True)
    cur = pd.Series(current).reset_index(drop=True)
    if categorical is None:
        categorical = not pd.api.types.is_numeric_dtype(ref)
    if categorical:
        cats = sorted(set(ref.astype(str)) | set(cur.astype(str)))
        r = ref.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        c = cur.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref.dropna(), edges)[0] / max(ref.notna().sum(), 1)
        c = np.histogram(cur.dropna(), edges)[0] / max(cur.notna().sum(), 1)
    r = np.clip(r, 1e-4, None)
    c = np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, numeric=None, categorical=None) -> pd.DataFrame:
    """Per-feature PSI and a two-sample test (KS for numeric, chi-square for categorical)."""
    if numeric is None or categorical is None:
        numeric, categorical = config.get_feature_lists()
    rows = []
    for f in numeric:
        stat = ks_2samp(reference[f].dropna(), current[f].dropna())
        rows.append({"feature": f, "type": "numeric", "psi": psi(reference[f], current[f], categorical=False),
                     "statistic": stat.statistic, "p_value": stat.pvalue})  # fmt: skip
    for f in categorical:
        table = pd.crosstab(
            np.r_[np.zeros(len(reference)), np.ones(len(current))],
            np.r_[reference[f].astype(str).to_numpy(), current[f].astype(str).to_numpy()],
        )
        chi2, pval, *_ = chi2_contingency(table)
        rows.append({"feature": f, "type": "categorical", "psi": psi(reference[f], current[f], categorical=True),
                     "statistic": chi2, "p_value": pval})  # fmt: skip
    out = pd.DataFrame(rows)
    out["status"] = pd.cut(out["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "moderate", "major"]).astype(str)
    out["label"] = out["feature"].map(lambda f: config.FEATURE_LABELS.get(f, f))
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def domain_classifier_auc(reference: pd.DataFrame, current: pd.DataFrame, max_rows: int = 5000, random_state: int = 0) -> float:
    """Can a model tell reference rows from deployment rows? AUROC ~0.5 = no detectable shift."""
    num, cat = config.get_feature_lists()
    if config.ID_COL in current.columns:
        # Resampled deployment data contains duplicate rows; a duplicate in both CV
        # folds would be "detected" by memorisation, not by real drift.
        current = current.drop_duplicates(subset=config.ID_COL)
    ref = reference.sample(min(max_rows, len(reference)), random_state=random_state)
    cur = current.sample(min(max_rows, len(current)), random_state=random_state)
    X = pd.concat([ref[num + cat], cur[num + cat]], ignore_index=True)
    d = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
    pipe = make_pipeline("xgboost", params={"n_estimators": 150, "max_depth": 3, "learning_rate": 0.1})
    p = cross_val_predict(pipe, X, d, cv=StratifiedKFold(3, shuffle=True, random_state=random_state), method="predict_proba")[:, 1]
    return ev.auroc(d, p)
