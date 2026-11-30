"""Subgroup performance audits.

A model can look good on average and still fail particular patients. For each
subgroup this module reports:
* sample size and outcome prevalence (representation);
* discrimination (AUROC with a bootstrap CI; small groups give wide CIs);
* calibration in the large (O/E); a ratio away from 1 means systematic
  over- or under-estimation of risk for that group;
* error rates at the deployed threshold (TPR/FPR, which equalized odds
  compares) and the selection rate (who gets the intervention).

No single fairness definition fits every case, and several are mutually
incompatible when base rates differ (Kleinberg et al., 2016; Chouldechova,
2017). Report them side by side and decide which matters for the use case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluation as ev


def subgroup_report(
    y,
    p,
    groups,
    threshold: float,
    clusters=None,
    n_boot: int = 300,
    min_n: int = 200,
    min_events: int = 20,
    random_state: int = 0,
    include_overall: bool = True,
) -> pd.DataFrame:
    """One row per subgroup with performance, calibration, and error rates."""
    y = np.asarray(y)
    p = np.asarray(p)
    groups = pd.Series(np.asarray(groups)).astype(str).to_numpy()
    clusters = None if clusters is None else np.asarray(clusters)

    labels = list(pd.Series(groups).value_counts().index)
    if include_overall:
        labels = ["Overall", *labels]

    rows = []
    for g in labels:
        mask = np.ones(len(y), bool) if g == "Overall" else groups == g
        yg, pg = y[mask], p[mask]
        cg = None if clusters is None else clusters[mask]
        row = {"group": g, "n": int(mask.sum()), "events": int(yg.sum()), "share": float(mask.mean())}
        row["prevalence"] = float(yg.mean()) if len(yg) else np.nan
        row["mean_risk"] = float(pg.mean()) if len(pg) else np.nan
        row["o_e_ratio"] = ev.observed_expected(yg, pg) if len(yg) else np.nan
        if 0 < yg.sum() < len(yg):
            ci = ev.bootstrap_metrics(
                yg, pg, metrics={"auroc": ev.auroc}, clusters=cg, n_boot=n_boot, random_state=random_state
            ).iloc[0]
            row.update(auroc=ci["estimate"], auroc_ci_low=ci["ci_low"], auroc_ci_high=ci["ci_high"])
            row["auprc"] = ev.auprc(yg, pg)
        else:
            row.update(auroc=np.nan, auroc_ci_low=np.nan, auroc_ci_high=np.nan, auprc=np.nan)
        row["brier"] = ev.brier(yg, pg) if len(yg) else np.nan
        tm = ev.threshold_metrics(yg, pg, threshold)
        row.update(
            tpr=tm["sensitivity"],
            fpr=1 - tm["specificity"],
            ppv=tm["ppv"],
            selection_rate=tm["alert_rate"],
        )
        row["low_sample_warning"] = bool(row["n"] < min_n or row["events"] < min_events)
        rows.append(row)
    return pd.DataFrame(rows)


def disparity_summary(report: pd.DataFrame, exclude_small: bool = True) -> dict:
    """Largest between-group gaps (ignores 'Overall' and, optionally, tiny groups)."""
    r = report[report["group"] != "Overall"]
    if exclude_small:
        r = r[~r["low_sample_warning"]]
    if len(r) < 2:
        return {"groups_compared": len(r)}
    sel = r["selection_rate"]
    return {
        "groups_compared": int(len(r)),
        "auroc_gap": float(r["auroc"].max() - r["auroc"].min()),
        "worst_auroc_group": str(r.loc[r["auroc"].idxmin(), "group"]),
        "tpr_gap": float(r["tpr"].max() - r["tpr"].min()),  # equal opportunity
        "fpr_gap": float(r["fpr"].max() - r["fpr"].min()),
        "equalized_odds_gap": float(max(r["tpr"].max() - r["tpr"].min(), r["fpr"].max() - r["fpr"].min())),
        "selection_rate_ratio": float(sel.min() / sel.max()) if sel.max() > 0 else np.nan,  # 4/5ths rule
        "o_e_min": float(r["o_e_ratio"].min()),
        "o_e_max": float(r["o_e_ratio"].max()),
        "worst_calibrated_group": str(r.loc[(r["o_e_ratio"] - 1).abs().idxmax(), "group"]),
    }


def calibration_by_group(y, p, groups, n_bins: int = 5, min_n: int = 200) -> pd.DataFrame:
    """Reliability-diagram data per subgroup (long format)."""
    y = np.asarray(y)
    p = np.asarray(p)
    groups = pd.Series(np.asarray(groups)).astype(str).to_numpy()
    frames = []
    for g in pd.unique(groups):
        mask = groups == g
        if mask.sum() < min_n:
            continue
        t = ev.calibration_table(y[mask], p[mask], n_bins=n_bins)
        t.insert(0, "group", g)
        frames.append(t)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def intersectional_groups(df: pd.DataFrame, columns: list[str], sep: str = " | ") -> pd.Series:
    """Combine attributes, e.g. race x sex, to look for intersectional gaps."""
    out = df[columns[0]].astype(str)
    for c in columns[1:]:
        out = out + sep + df[c].astype(str)
    return out
