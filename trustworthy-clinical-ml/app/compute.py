"""Cached computations shared by several pages (keyed on simple arguments)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from common import calib, get_artifacts, test, threshold_for
from clinml import config, decision, explain, fairness, los, shift
from clinml import evaluation as ev
from clinml import uncertainty as unc

AUDIT_ATTRIBUTES = ["race", "gender", "age_group", "insurance"]
DIMENSIONS = [
    ("Problem validity", "Are we predicting the right thing?"),
    ("Predictive performance", "Does it predict accurately?"),
    ("Generalization", "Does performance hold in new settings?"),
    ("Calibration", "Do predicted probabilities match observed outcomes?"),
    ("Uncertainty", "How certain should we be about a prediction?"),
    ("Interpretability", "What drives the model output?"),
    ("Subgroup reliability", "Does performance hold across patient groups?"),
    ("Clinical utility", "Would using the prediction improve a decision?"),
]


def _cols(model: str) -> list[str]:
    return list(get_artifacts().models[model].named_steps["preprocess"].feature_names_in_)


@st.cache_data(show_spinner=False)
def subgroup_report(model: str, alert_rate: float, attribute: str, n_boot: int = 200) -> pd.DataFrame:
    t = test()
    thr = threshold_for(model, alert_rate)
    return fairness.subgroup_report(t[config.TARGET], t[f"risk_{model}"], t[attribute], thr, clusters=t[config.GROUP_COL], n_boot=n_boot)


@st.cache_data(show_spinner=False)
def bootstrap_table(model: str, n_boot: int = 300) -> pd.DataFrame:
    t = test()
    return ev.bootstrap_metrics(t[config.TARGET].to_numpy(), t[f"risk_{model}"].to_numpy(), clusters=t[config.GROUP_COL], n_boot=n_boot)


@st.cache_data(show_spinner=False)
def shap_frames(model: str, n: int = 2000) -> dict:
    art = get_artifacts()
    sample = test().sample(min(n, len(test())), random_state=0).reset_index(drop=True)
    res = explain.compute_shap(art.models[model], sample, background=calib())
    imp = explain.global_importance(res)
    imp["label"] = imp["feature"].map(lambda f: config.FEATURE_LABELS.get(f, f))
    bees = explain.beeswarm_frame(res, top_k=12)
    bees["label"] = bees["feature"].map(lambda f: config.FEATURE_LABELS.get(f, f))
    return {"importance": imp, "beeswarm": bees, "by_source": res.by_source(), "base_value": res.base_value, "sample": sample}


@st.cache_data(show_spinner=False)
def patient_shap(model: str, encounter_id: int) -> dict:
    art = get_artifacts()
    row = test()[test()[config.ID_COL] == encounter_id]
    res = explain.compute_shap(art.models[model], row, background=calib())
    return {"by_source": res.by_source().iloc[0], "base_value": res.base_value}


@st.cache_data(show_spinner=False)
def conformal(model: str, confidence: float, method: str, attribute: str) -> dict:
    art = get_artifacts()
    c, t = calib(), test()
    cols = _cols(model)
    yc, yt = c[config.TARGET].to_numpy(), t[config.TARGET].to_numpy()
    if method == "marginal":
        sets = unc.split_conformal_sets(art.models[model], c[cols], yc, t[cols], confidence)
    elif method == "mondrian":
        sets = unc.mondrian_conformal_sets(art.models[model], c[cols], yc, c[attribute], t[cols], t[attribute], confidence)
    else:
        sets = unc.label_conditional_sets(c[f"risk_{model}"], yc, t[f"risk_{model}"], confidence)
    return {
        "sets": sets,
        "coverage": unc.coverage_table(yt, sets, t[attribute]),
        "composition": unc.set_composition(sets, t[attribute]),
        "composition_overall": unc.set_composition(sets),
        "thresholds": unc.label_conditional_thresholds(c[f"risk_{model}"], yc, confidence),
    }


@st.cache_data(show_spinner=False)
def risk_control(model: str, risk: str, target_level: float, confidence_level: float) -> dict:
    art = get_artifacts()
    c = calib()
    return unc.risk_controlled_threshold(art.models[model], c[_cols(model)], c[config.TARGET], risk, target_level, confidence_level)


@st.cache_data(show_spinner=False)
def los_intervals(confidence: float, score: str) -> pd.DataFrame:
    art = get_artifacts()
    return los.conformal_intervals(art.los_model, calib(), test(), confidence, score)


@st.cache_data(show_spinner=False)
def shifted(model: str, scenario: str, severity: float, alert_rate: float) -> dict:
    art = get_artifacts()
    c, t = calib(), test()
    sh = shift.simulate_shift(t, scenario, severity, random_state=1)
    p_ref = t[f"risk_{model}"].to_numpy()
    p_new = art.models[model].predict_proba(sh[_cols(model)])[:, 1]
    thr = threshold_for(model, alert_rate)
    cal_ref = ev.calibration_table(t[config.TARGET], p_ref).assign(dataset="Reference")
    cal_new = ev.calibration_table(sh[config.TARGET], p_new).assign(dataset="Deployment")
    return {
        "comparison": shift.evaluate_under_shift(t[config.TARGET], p_ref, sh[config.TARGET], p_new, thr),
        "drift": shift.drift_report(c, sh),
        "domain_auc": shift.domain_classifier_auc(c, sh),
        "unfamiliar_rate": float(art.detector.score(sh)["unfamiliar"].mean()),
        "calibration": pd.concat([cal_ref, cal_new], ignore_index=True),
        "max_risk": float(max(np.quantile(p_new, 0.995), np.quantile(p_ref, 0.995))),
    }


@st.cache_data(show_spinner=False)
def action_mix(model: str, confidence: float) -> pd.DataFrame:
    t = test()
    sets = conformal(model, confidence, "label", "age_group")["sets"]
    actions = decision.action_policy(sets, t["unfamiliar"].to_numpy())
    return decision.policy_summary(t[config.TARGET], actions)


# --------------------------------------------------------------------------- #
# Trust report card
# --------------------------------------------------------------------------- #


@st.cache_data(show_spinner=False)
def scorecard(model: str, alert_rate: float) -> list[dict]:
    """Automated checks, grouped by the eight trustworthiness dimensions."""
    art = get_artifacts()
    t = test()
    y, p = t[config.TARGET].to_numpy(), t[f"risk_{model}"].to_numpy()
    thr = threshold_for(model, alert_rate)
    m = ev.classification_metrics(y, p, thr)
    boot = bootstrap_table(model).set_index("metric")
    checks: list[dict] = []

    def add(dim, name, status, detail, page):
        checks.append({"dimension": dim, "check": name, "status": status, "detail": detail, "page": page})

    # 1. Problem validity
    flow = pd.DataFrame(art.metrics["cohort_flow"])
    removed = int(flow.loc[flow["step"].str.contains("death", case=False), "removed"].sum())
    add("Problem validity", "Patients who cannot have the outcome are excluded", "pass",
        f"{removed:,} encounters ending in death or hospice are removed, so 'not readmitted' never means 'died'.", "views/problem_validity.py")  # fmt: skip
    add("Problem validity", "The label is a proxy for the real goal", "warn",
        "'Readmitted to a hospital in this network within 30 days' stands in for 'a deterioration that follow-up "
        "could prevent'. Readmissions elsewhere and deaths after discharge are invisible.", "views/problem_validity.py")  # fmt: skip

    # 2. Predictive performance
    lo, hi = boot.loc["auroc", "ci_low"], boot.loc["auroc", "ci_high"]
    status = "fail" if lo <= 0.5 else ("pass" if m["auroc"] >= 0.7 else "warn")
    add("Predictive performance", "Discrimination clearly above chance", status,
        f"AUROC {m['auroc']:.3f} (95% CI {lo:.3f}–{hi:.3f}): good enough to prioritise outreach, not to make individual decisions alone.",
        "views/performance.py")  # fmt: skip
    overlap = art.metrics.get("checks", {}).get("patient_overlap_train_test", 0.0)
    leak = art.leakage
    extra = ""
    if leak is not None:
        worst = leak.loc[leak["auroc_inflation"].idxmax()]
        extra = f" The leaky alternative ({worst['experiment'].lower()}) would have reported AUROC {worst['auroc']:.3f}."
    add("Predictive performance", "Validation is leak-free", "pass" if overlap == 0 else "fail",
        f"Splits are patient-disjoint, preprocessing is fit inside the pipeline, features use only information available at discharge.{extra}",
        "views/leakage.py")  # fmt: skip

    # 3. Generalization
    temporal = art.metrics.get("temporal", {}).get(model)
    if temporal:
        drop = m["auroc"] - temporal["auroc"]
        oe = temporal["o_e_ratio"]
        status = "pass" if drop < 0.03 and 0.9 <= oe <= 1.1 else "warn"
        add("Generalization", "Holds up on later patients (temporal validation)", status,
            f"Trained on earlier encounters, tested on the latest: AUROC {temporal['auroc']:.3f} (vs {m['auroc']:.3f}), "
            f"O/E {oe:.2f}" + (". Risk is over-estimated over time, so recalibrate before deploying." if oe < 0.9 else "."),
            "views/generalization.py")  # fmt: skip
    sub = shift.simulate_shift(t, "elective_center", 1.0)
    auc_sub = ev.auroc(sub[config.TARGET], art.models[model].predict_proba(sub[_cols(model)])[:, 1])
    add("Generalization", "Transports to a different case mix", "pass" if m["auroc"] - auc_sub < 0.03 else "warn",
        f"AUROC {auc_sub:.3f} on elective/referral admissions (a proxy for a different hospital). True external validation needs a second site.",
        "views/generalization.py")  # fmt: skip

    # 4. Calibration
    oe = m["o_e_ratio"]
    add("Calibration", "Calibration in the large (O/E 0.9–1.1)", "pass" if 0.9 <= oe <= 1.1 else "fail",
        f"Observed ÷ expected readmissions = {oe:.2f} on held-out patients from the same period.", "views/performance.py")  # fmt: skip
    slope = m["calibration_slope"]
    add("Calibration", "Calibration slope (0.8–1.2)", "pass" if 0.8 <= slope <= 1.2 else "warn",
        f"Slope {slope:.2f} (below 1 = overconfident, above 1 = underconfident).", "views/performance.py")  # fmt: skip

    # 5. Uncertainty
    cm = conformal(model, 0.9, "marginal", "age_group")["coverage"].iloc[0]
    cl = conformal(model, 0.9, "label", "age_group")["coverage"].iloc[0]
    add("Uncertainty", "90% prediction sets cover readmitted patients", "pass" if cl["coverage_readmitted"] >= 0.85 else "warn",
        f"Class-conditional sets cover {cl['coverage_readmitted']:.0%} of readmitted patients. Standard sets cover only "
        f"{cm['coverage_readmitted']:.0%}, despite {cm['coverage']:.0%} overall.", "views/uncertainty.py")  # fmt: skip
    rc = risk_control(model, "recall", 0.8, 0.9)
    if rc["threshold"] is not None:
        burden = float(np.mean(p >= rc["threshold"]))
        add("Uncertainty", "A guaranteed operating point exists", "warn" if burden > 0.5 else "pass",
            f"Catching ≥ 80% of readmissions can be guaranteed (90% confidence) at risk ≥ {rc['threshold']:.0%}, "
            f"but that flags {burden:.0%} of patients.", "views/uncertainty.py")  # fmt: skip
    flag_rate = float(t["unfamiliar"].mean())
    add("Uncertainty", "Unfamiliar patients are detected", "pass",
        f"{flag_rate:.1%} of test patients fall outside the training distribution (PCA T²/Q above the 99th percentile); "
        "the policy abstains on them.", "views/uncertainty.py")  # fmt: skip

    # 6. Interpretability
    stab = art.tables.get("stability")
    if stab is not None and model == "xgboost":
        summ = explain.stability_summary(stab)
        top3_stable = bool((summ.head(3)["worst_rank"] <= 3).all())
        jac = explain.topk_jaccard(stab, 5)
        add("Interpretability", "Explanations are stable under retraining", "pass" if top3_stable and jac >= 0.6 else "warn",
            f"The top 3 drivers are {'identical' if top3_stable else 'not identical'} across 5 refits, but the top-5 sets overlap only "
            f"{jac:.2f} (Jaccard). Do not over-read ranks below 3.", "views/explainability.py")  # fmt: skip
    else:
        add("Interpretability", "Explanations are stable under retraining", "info",
            "Stability is computed for XGBoost; logistic-regression coefficients are fixed given the data.", "views/explainability.py")  # fmt: skip

    # 7. Subgroup reliability
    reports = {a: subgroup_report(model, alert_rate, a) for a in AUDIT_ATTRIBUTES}
    gaps = {a: fairness.disparity_summary(r) for a, r in reports.items()}
    worst_attr = max(gaps, key=lambda a: gaps[a].get("auroc_gap", 0))
    g = gaps[worst_attr]
    gap = g.get("auroc_gap", 0)
    add("Subgroup reliability", "Similar discrimination across groups (gap < 0.05)", "pass" if gap < 0.05 else ("warn" if gap < 0.10 else "fail"),
        f"Largest AUROC gap {gap:.3f}, by {worst_attr.replace('_', ' ')} (worst: {g.get('worst_auroc_group')}).", "views/fairness.py")  # fmt: skip
    bad = []
    for r in reports.values():
        rr = r[(r["group"] != "Overall") & ~r["low_sample_warning"]]
        bad += [f"{row.group} ({row.o_e_ratio:.2f})" for row in rr.itertuples() if not 0.8 <= row.o_e_ratio <= 1.25]
    add("Subgroup reliability", "Calibrated within every group (O/E 0.8–1.25)", "pass" if not bad else "warn",
        "All adequately sized groups are within range." if not bad else "Out of range: " + ", ".join(bad) + ".", "views/fairness.py")  # fmt: skip
    small = [f"{row.group} (n={row.n})" for r in reports.values() for row in r.itertuples() if row.group != "Overall" and row.low_sample_warning]
    add("Subgroup reliability", "Every audited group is large enough to judge", "pass" if not small else "warn",
        "All audited groups have ≥ 200 patients and ≥ 20 events." if not small else "Too small for reliable estimates: " + ", ".join(small) + ".",
        "views/fairness.py")  # fmt: skip

    # 8. Clinical utility
    nb = ev.net_benefit_curve(y, p, np.array([thr])).iloc[0]
    add("Clinical utility", "Net benefit at the operating threshold", "pass" if nb["model"] > max(nb["treat_all"], 0) else "fail",
        f"Net benefit {nb['model']:.4f} vs treat-all {nb['treat_all']:.4f} and treat-none 0 at risk ≥ {thr:.1%}.", "views/decision.py")  # fmt: skip
    mix = action_mix(model, 0.8).set_index("action")
    call_rate = mix.loc["Call", "readmission_rate"] if "Call" in mix.index else np.nan
    no_call_rate = mix.loc["No call", "readmission_rate"] if "No call" in mix.index else np.nan
    add("Clinical utility", "The action policy separates risk", "pass" if call_rate > 2 * no_call_rate else "warn",
        f"Patients routed to 'call' are readmitted {call_rate:.0%} of the time vs {no_call_rate:.0%} for 'no call'; "
        f"{mix['share'].get('Defer to clinician', 0):.0%} are deferred to a clinician.", "views/decision.py")  # fmt: skip
    return checks
