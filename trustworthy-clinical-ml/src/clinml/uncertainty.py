"""Conformal prediction: risk predictions with a coverage guarantee.

Split conformal prediction (here through MAPIE) turns any fitted classifier
into a set predictor. With confidence level 1 - alpha, the set
{no readmission, readmission} contains the true outcome for at least
1 - alpha of future patients, provided they are exchangeable with the
calibration patients.

For binary outcomes the sets mean:
    {0}    -> "low risk"  (model confidently rules out readmission)
    {1}    -> "high risk" (model confidently rules in readmission)
    {0, 1} -> "uncertain" (defer to clinical judgement)
    {}     -> "atypical"  (no label is plausible enough; review the case)

Two caveats:
1. The guarantee is *marginal*, averaged over everyone. Coverage can be much
   lower for a subgroup, or for the patients who are actually readmitted.
   Group-conditional (Mondrian) and label-conditional calibration fix this.
2. The guarantee assumes exchangeability; under distribution shift it fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from mapie.classification import SplitConformalClassifier

SET_LABELS = {
    (True, False): "Low risk {0}",
    (False, True): "High risk {1}",
    (True, True): "Uncertain {0,1}",
    (False, False): "Atypical {}",
}
SET_ORDER = ["Low risk {0}", "Uncertain {0,1}", "High risk {1}", "Atypical {}"]


def split_conformal_sets(model, X_cal, y_cal, X_test, confidence_level: float = 0.9) -> np.ndarray:
    """Standard split conformal (LAC score) via MAPIE. Returns bool (n, 2)."""
    mapie = SplitConformalClassifier(
        estimator=model, confidence_level=confidence_level, conformity_score="lac", prefit=True
    )
    mapie.conformalize(X_cal, np.asarray(y_cal))
    _, sets = mapie.predict_set(X_test)
    return np.asarray(sets[:, :, 0], dtype=bool)


def mondrian_conformal_sets(
    model,
    X_cal,
    y_cal,
    groups_cal,
    X_test,
    groups_test,
    confidence_level: float = 0.9,
    min_group_size: int = 100,
) -> np.ndarray:
    """Group-conditional (Mondrian) conformal: calibrate separately per group.

    Gives >= 1 - alpha coverage *within each group* (e.g. each race or age
    band). Groups with too few calibration patients fall back to the marginal
    calibration; that is a representation problem worth flagging.
    """
    y_cal = np.asarray(y_cal)
    groups_cal = np.asarray(groups_cal).astype(str)
    groups_test = np.asarray(groups_test).astype(str)
    sets = split_conformal_sets(model, X_cal, y_cal, X_test, confidence_level)  # fallback
    for g in np.unique(groups_test):
        cal_mask = groups_cal == g
        test_mask = groups_test == g
        if cal_mask.sum() < min_group_size:
            continue
        sets[test_mask] = split_conformal_sets(
            model, X_cal[cal_mask], y_cal[cal_mask], X_test[test_mask], confidence_level
        )
    return sets


def label_conditional_sets(p_cal, y_cal, p_test, confidence_level: float = 0.9) -> np.ndarray:
    """Class-conditional conformal with LAC scores (implemented in NumPy).

    Calibrates a separate threshold for each true label, so coverage holds
    *among readmitted patients* and *among non-readmitted patients*
    separately. Marginal conformal can reach 90% coverage on a 11%-prevalence
    outcome while covering almost none of the readmitted patients.
    """
    p_cal = np.asarray(p_cal, dtype=float)
    p_test = np.asarray(p_test, dtype=float)
    y_cal = np.asarray(y_cal)
    proba_cal = np.column_stack([1 - p_cal, p_cal])
    proba_test = np.column_stack([1 - p_test, p_test])
    alpha = 1 - confidence_level
    sets = np.zeros((len(p_test), 2), dtype=bool)
    for k in (0, 1):
        scores = 1 - proba_cal[y_cal == k, k]
        n = len(scores)
        level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
        q = np.quantile(scores, level, method="higher")
        sets[:, k] = (1 - proba_test[:, k]) <= q
    return sets


def label_conditional_thresholds(p_cal, y_cal, confidence_level: float = 0.9) -> dict:
    """The two risk cut-offs implied by label-conditional conformal.

    risk <  rule_out_below -> "readmission" leaves the set (rule out)
    risk >  rule_in_above  -> "no readmission" leaves the set (rule in)
    in between             -> both labels stay plausible (uncertain)
    """
    p_cal = np.asarray(p_cal, dtype=float)
    y_cal = np.asarray(y_cal)
    alpha = 1 - confidence_level

    def _q(scores):
        n = len(scores)
        return float(np.quantile(scores, min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0), method="higher"))

    q1 = _q(1 - p_cal[y_cal == 1])  # nonconformity of readmitted patients
    q0 = _q(p_cal[y_cal == 0])  # nonconformity of non-readmitted patients
    return {"rule_out_below": 1 - q1, "rule_in_above": q0}


def set_labels(sets: np.ndarray) -> np.ndarray:
    return np.array([SET_LABELS[(bool(a), bool(b))] for a, b in sets])


def coverage_table(y, sets: np.ndarray, groups=None) -> pd.DataFrame:
    """Coverage overall and per group, split by true outcome."""
    y = np.asarray(y).astype(int)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)
    df = pd.DataFrame({"y": y, "covered": covered, "size": size, "label": set_labels(sets)})
    df["group"] = "Overall" if groups is None else np.asarray(groups).astype(str)

    def _summ(d: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "n": len(d),
                "coverage": d["covered"].mean(),
                "coverage_readmitted": d.loc[d["y"] == 1, "covered"].mean() if (d["y"] == 1).any() else np.nan,
                "coverage_not_readmitted": d.loc[d["y"] == 0, "covered"].mean() if (d["y"] == 0).any() else np.nan,
                "mean_set_size": d["size"].mean(),
                "uncertain_rate": (d["size"] == 2).mean(),
                "empty_rate": (d["size"] == 0).mean(),
            }
        )

    parts = [_summ(df).rename("Overall")]
    if groups is not None:
        parts += [_summ(d).rename(g) for g, d in df.groupby("group", sort=True)]
    out = pd.DataFrame(parts)
    out.index.name = "group"
    return out.reset_index()


def set_composition(sets: np.ndarray, groups=None) -> pd.DataFrame:
    """Share of each set type (optionally per group), for stacked bar charts."""
    labels = set_labels(sets)
    df = pd.DataFrame({"set": labels, "group": "Overall" if groups is None else np.asarray(groups).astype(str)})
    out = df.groupby(["group", "set"]).size().rename("n").reset_index()
    out["share"] = out["n"] / out.groupby("group")["n"].transform("sum")
    return out


# --------------------------------------------------------------------------- #
# Risk control (Learn-then-Test, via MAPIE)
# --------------------------------------------------------------------------- #


def risk_controlled_threshold(
    model,
    X_cal,
    y_cal,
    risk: str = "recall",
    target_level: float = 0.8,
    confidence_level: float = 0.9,
    grid=None,
) -> dict:
    """Pick an alert threshold whose performance is *guaranteed*, not just estimated.

    Example: risk="recall", target_level=0.8, confidence_level=0.9 returns the
    thresholds for which, with 90% confidence, at least 80% of readmissions are
    flagged on future exchangeable patients. MAPIE's BinaryClassificationController
    tests every candidate threshold (Learn-then-Test with Hoeffding-Bentkus
    p-values and a family-wise error correction). If no threshold passes, the
    honest answer is that the model cannot support that requirement.
    """
    import warnings

    from mapie.risk_control import BinaryClassificationController

    grid = np.round(np.arange(0.02, 0.61, 0.01), 2) if grid is None else np.asarray(grid)
    ctrl = BinaryClassificationController(
        predict_function=model.predict_proba,
        risk=risk,
        target_level=target_level,
        confidence_level=confidence_level,
        list_predict_params=grid,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ctrl.calibrate(X_cal, np.asarray(y_cal))
    valid = np.asarray(ctrl.valid_predict_params, dtype=float)
    best = ctrl.best_predict_param
    return {
        "risk": risk,
        "target_level": target_level,
        "confidence_level": confidence_level,
        "threshold": None if best is None else float(best),
        "valid_thresholds": valid.tolist(),
        "grid": grid.tolist(),
        "p_values": np.asarray(ctrl.p_values, dtype=float).ravel().tolist(),
    }
