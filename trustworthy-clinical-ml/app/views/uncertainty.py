import numpy as np
import pandas as pd
import streamlit as st

import charts
from common import ATTRIBUTE_LABELS, context_line, current_model, current_threshold, page_header, show_table, takeaway, test
from compute import conformal, los_intervals, risk_control
from clinml import config
from clinml import evaluation as ev
from clinml import los

model = current_model()
t = test()
page_header("Uncertainty & risk control", "How sure should we be? Prediction sets, guaranteed operating points, intervals, and unfamiliar cases (MAPIE)")
context_line()

tab1, tab2, tab3, tab4 = st.tabs(["Prediction sets", "Risk control", "Length-of-stay intervals", "Unfamiliar patients"])

# --------------------------------------------------------------------------- #
with tab1:
    METHODS = {"marginal": "Standard", "mondrian": "Per group (Mondrian)", "label": "Per class"}
    c1, c2, c3 = st.columns([0.28, 0.42, 0.30])
    confidence = c1.slider("Confidence level", 0.70, 0.95, 0.90, 0.05, format="%.2f")
    method = c2.segmented_control("Calibration", list(METHODS), format_func=METHODS.get, default="marginal", key="conf_method") or "marginal"
    attribute = c3.selectbox("Break down by", ["age_group", "race", "gender", "insurance"], format_func=ATTRIBUTE_LABELS.get)
    with st.spinner("Calibrating prediction sets..."):
        res = conformal(model, confidence, method, attribute)
    cov = res["coverage"]
    overall = cov[cov["group"] == "Overall"].iloc[0]
    c = st.columns(5)
    c[0].metric("Coverage, all patients", f"{overall['coverage']:.1%}", f"target {confidence:.0%}", delta_color="off", delta_arrow="off", border=True)
    c[1].metric("Coverage, readmitted", f"{overall['coverage_readmitted']:.1%}", border=True, help="Readmitted patients whose set contains 'readmitted'.")
    c[2].metric("Coverage, not readmitted", f"{overall['coverage_not_readmitted']:.1%}", border=True)
    c[3].metric("Uncertain {0,1}", f"{overall['uncertain_rate']:.1%}", border=True, help="Both outcomes plausible: defer to clinical judgement.")
    c[4].metric("Atypical {}", f"{overall['empty_rate']:.1%}", border=True, help="No outcome plausible at this level: review the case.")
    if method == "marginal" and overall["coverage_readmitted"] < confidence - 0.1:
        st.warning(
            f"The {confidence:.0%} guarantee holds **on average** ({overall['coverage']:.1%}), but only "
            f"**{overall['coverage_readmitted']:.0%} of readmitted patients** are covered. With an 11% base rate, calibration "
            "can reach the target by covering the non-readmitted majority and dropping the label that matters. Switch to "
            "**Per class** calibration to fix it.",
            icon=":material/warning:",
        )
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Coverage by {ATTRIBUTE_LABELS[attribute].lower()}**")
        g = cov[cov["group"] != "Overall"].copy()
        g["label"] = g.apply(lambda r: f"{r['group']}  (n={int(r['n']):,})", axis=1)
        long = g.melt(id_vars=["label"], value_vars=["coverage", "coverage_readmitted"], var_name="series", value_name="value")
        long["series"] = long["series"].map({"coverage": "All patients", "coverage_readmitted": "Readmitted patients"})
        st.altair_chart(charts.paired_dot_chart(long, ["All patients", "Readmitted patients"], "Coverage", ".1%", ref=confidence), width="stretch")
        st.caption("The vertical line is the target. Mondrian calibration equalises coverage across groups; class-conditional calibration equalises it across outcomes.")
    with right:
        st.markdown("**What the sets look like**")
        comp = pd.concat([res["composition_overall"], res["composition"]], ignore_index=True)
        order = ["Overall"] + sorted(res["composition"]["group"].unique())
        st.altair_chart(charts.set_composition_chart(comp, order), width="stretch")
        st.caption("Low risk {0}: readmission ruled out. High risk {1}: ruled in. Uncertain {0,1}: both remain plausible.")
    if method == "label":
        th = res["thresholds"]
        st.markdown(f"Class-conditional sets reduce to two cut-offs: below **{th['rule_out_below']:.1%}** readmission is ruled out; above "
                    f"**{th['rule_in_above']:.1%}** 'no readmission' is ruled out; in between, the case is uncertain.")  # fmt: skip
        hist = pd.DataFrame({"risk": t[f"risk_{model}"], "outcome": np.where(t[config.TARGET] == 1, "Readmitted <30d", "Not readmitted")})
        st.altair_chart(charts.risk_histogram(hist, current_threshold(), rules={"rule-out": th["rule_out_below"], "rule-in": th["rule_in_above"]}), width="stretch")
    show_table(cov, "Coverage table", fmt={c: "{:.3f}" for c in cov.columns if c not in ("group", "n")})

# --------------------------------------------------------------------------- #
with tab2:
    st.markdown(
        "A threshold chosen on validation data has *estimated* performance. **Risk control** (Learn-then-Test, "
        "MAPIE's `BinaryClassificationController`) picks a threshold whose performance is *guaranteed* with a stated "
        "confidence on future patients, or reports that no threshold can meet the requirement."
    )
    c1, c2, c3 = st.columns(3)
    risk_name = c1.segmented_control("Requirement", ["recall", "precision"], format_func={"recall": "Sensitivity ≥ target",
                                     "precision": "PPV ≥ target"}.get, default="recall", key="rc_risk") or "recall"  # fmt: skip
    target = c2.slider("Target level", 0.1, 0.95, 0.8 if risk_name == "recall" else 0.25, 0.05)
    conf = c3.slider("Confidence", 0.8, 0.99, 0.9, 0.01)
    rc = risk_control(model, risk_name, float(target), float(conf))
    y, p = t[config.TARGET].to_numpy(), t[f"risk_{model}"].to_numpy()
    if rc["threshold"] is None:
        st.error(
            f"**No threshold can guarantee {'sensitivity' if risk_name == 'recall' else 'PPV'} ≥ {target:.0%} with {conf:.0%} confidence.** "
            "The model cannot support this requirement, and the honest decision is not to use it for this purpose.",
            icon=":material/block:",
        )
    else:
        m = ev.threshold_metrics(y, p, rc["threshold"])
        c = st.columns(4)
        c[0].metric("Guaranteed threshold", f"risk ≥ {rc['threshold']:.0%}", border=True,
                    help=f"Highest-utility threshold among the {len(rc['valid_thresholds'])} that pass the test.")  # fmt: skip
        c[1].metric("Test sensitivity", f"{m['sensitivity']:.1%}", f"required ≥ {target:.0%}" if risk_name == "recall" else None, delta_color="off", delta_arrow="off", border=True)
        c[2].metric("Test PPV", f"{m['ppv']:.1%}", f"required ≥ {target:.0%}" if risk_name == "precision" else None, delta_color="off", delta_arrow="off", border=True)
        c[3].metric("Patients flagged", f"{m['alert_rate']:.0%}", "the price of the guarantee", delta_color="off", delta_arrow="off", border=True)
    curve = ev.threshold_curve(y, p, np.round(np.arange(0.02, 0.61, 0.01), 2))
    long = curve.melt(id_vars="threshold", value_vars=["sensitivity", "ppv", "alert_rate"], var_name="metric", value_name="value")
    long["metric"] = long["metric"].map({"sensitivity": "Sensitivity", "ppv": "PPV", "alert_rate": "Alert rate"})
    st.altair_chart(charts.threshold_chart(long, rc["threshold"] if rc["threshold"] is not None else current_threshold(),
                                         "risk-controlled threshold" if rc["threshold"] is not None else "current threshold"), width="stretch")
    st.caption("Test-set curves. The vertical line marks the risk-controlled threshold (or the current threshold if none is valid).")

# --------------------------------------------------------------------------- #
with tab3:
    st.markdown(
        "Regression task: predict **length of stay at admission** (XGBoost on admission-time features). "
        "MAPIE split-conformal intervals come in two flavours: **absolute** (same width for everyone) and **gamma** "
        "(width grows with the prediction)."
    )
    c1, c2 = st.columns(2)
    score = c1.segmented_control("Interval type", ["absolute", "gamma"], default="absolute", key="los_score") or "absolute"
    conf_los = c2.slider("Confidence ", 0.7, 0.95, 0.9, 0.05)
    iv = los_intervals(float(conf_los), score)
    by = los.coverage_by_stay(iv)
    reg = los.regression_metrics(iv["y"], iv["pred"])
    c = st.columns(4)
    c[0].metric("MAE", f"{reg['mae']:.2f} days", border=True)
    c[1].metric("R²", f"{reg['r2']:.3f}", border=True, help="Low: length of stay is hard to predict at admission.")
    c[2].metric("Coverage", f"{iv['covered'].mean():.1%}", f"target {conf_los:.0%}", delta_color="off", delta_arrow="off", border=True)
    c[3].metric("Mean interval width", f"{iv['width'].mean():.1f} days", border=True)
    by["label"] = by.apply(lambda r: f"{r['stay']}  (n={int(r['n']):,})", axis=1)
    long = by.melt(id_vars=["label"], value_vars=["coverage"], var_name="series", value_name="value")
    long["series"] = "Coverage"
    st.altair_chart(charts.paired_dot_chart(long, ["Coverage"], "Coverage by actual length of stay", ".0%", ref=conf_los), width="stretch")
    st.caption("Marginal coverage hides that long stays, the ones bed managers worry about, are covered far less often. Adaptive (gamma) intervals help but don't fix it.")

# --------------------------------------------------------------------------- #
with tab4:
    st.markdown(
        "Conformal guarantees assume new patients resemble the calibration patients. For patients who don't, the "
        "model's error rate is simply unknown. A PCA model of the training data (Hotelling T² and reconstruction "
        "error, from the modelling part of the project) flags patients beyond the 99th calibration percentile."
    )
    flag = t["unfamiliar"].to_numpy()
    y, p = t[config.TARGET].to_numpy(), t[f"risk_{model}"].to_numpy()
    c = st.columns(4)
    c[0].metric("Unfamiliar test patients", f"{flag.mean():.1%}", f"{flag.sum():,} patients", delta_color="off", delta_arrow="off", border=True)
    c[1].metric("Readmission rate (unfamiliar)", f"{y[flag].mean():.1%}", f"vs {y[~flag].mean():.1%} familiar", delta_color="off", delta_arrow="off", border=True)
    c[2].metric("O/E (unfamiliar)", f"{ev.observed_expected(y[flag], p[flag]):.2f}", f"vs {ev.observed_expected(y[~flag], p[~flag]):.2f} familiar", delta_color="off", delta_arrow="off", border=True)
    c[3].metric("Brier (unfamiliar)", f"{ev.brier(y[flag], p[flag]):.3f}", f"vs {ev.brier(y[~flag], p[~flag]):.3f} familiar", delta_color="inverse", border=True)
    num = ["number_inpatient", "number_emergency", "number_outpatient", "num_medications", "time_in_hospital", "number_diagnoses", "age_years"]
    prof = pd.DataFrame({"feature": [config.FEATURE_LABELS.get(f, f) for f in num], "familiar (mean)": [t.loc[~flag, f].mean() for f in num],
                         "unfamiliar (mean)": [t.loc[flag, f].mean() for f in num]})  # fmt: skip
    st.markdown("**What makes them unusual?**")
    st.dataframe(prof, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.1f") for c in prof.columns[1:]})
    st.caption("Unfamiliar patients are mostly extreme utilisers: frequent admissions and ED visits far beyond the training norm. The policy on the Decision page abstains for them.")

takeaway(
    "Uncertainty tools answer different questions. Prediction sets ask how sure we are about this patient. Risk control "
    "asks whether we can promise a performance level. The unfamiliarity score asks whether the model should be used for "
    "this patient at all. All three assume the future resembles the calibration data, so re-check them after any shift."
)
