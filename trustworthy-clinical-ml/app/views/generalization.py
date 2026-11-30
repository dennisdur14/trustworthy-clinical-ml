import numpy as np
import pandas as pd
import streamlit as st

import charts
from common import MODEL_LABELS, context_line, current_alert_rate, current_model, get_artifacts, page_header, show_table, takeaway
from compute import shifted
from clinml.shift import SCENARIOS

art = get_artifacts()
model = current_model()
page_header("Generalization & distribution shift", "Does performance hold on later patients and in new settings, and would monitoring notice if it didn't?")
context_line()

tab1, tab2 = st.tabs(["Over time (temporal validation)", "Deployment simulator"])

# --------------------------------------------------------------------------- #
with tab1:
    tm = art.metrics.get("temporal", {}).get(model)
    rnd = art.metrics["models"][model]
    if tm:
        c = st.columns(4)
        c[0].metric("AUROC, random patient split", f"{rnd['auroc']:.3f}", border=True)
        c[1].metric("AUROC, train past → test future", f"{tm['auroc']:.3f}", f"{tm['auroc'] - rnd['auroc']:+.3f}", border=True)
        c[2].metric("O/E on future patients", f"{tm['o_e_ratio']:.2f}", f"{tm['o_e_ratio'] - 1:+.2f} vs ideal 1.00", delta_color="off", delta_arrow="off", border=True)
        c[3].metric("Readmission rate (future)", f"{tm['prevalence']:.1%}", f"model expects {tm['mean_predicted']:.1%}", delta_color="off", delta_arrow="off", border=True)

    curve = art.tables.get("temporal_curve")
    if curve is not None:
        left, right = st.columns(2)
        with left:
            st.markdown("**A frozen model ages: AUROC by later period**")
            st.altair_chart(charts.line_chart(curve, "period", "auroc", None, "Period after training (equal-sized, chronological)", "AUROC",
                                              y_format=".3f"), width="stretch")  # fmt: skip
        with right:
            st.markdown("**…and calibration drifts: O/E by later period**")
            st.altair_chart(charts.line_chart(curve, "period", "o_e_ratio", None, "Period after training (equal-sized, chronological)",
                                              "Observed ÷ expected", y_format=".2f", rules={"y:ideal": 1.0}), width="stretch")  # fmt: skip
        st.caption("XGBoost trained on the first 40% of encounters (by time) and scored on six later periods. No retraining, no recalibration.")

    st.markdown("**How we know the order of encounters**")
    st.markdown(
        "The file has no dates. But drugs have FDA dates, so they work as a clock. If `encounter_id` is chronological, "
        "drugs should never appear before their approval, and prescribing should react to safety news."
    )
    usage = art.tables.get("drug_usage")
    if usage is not None:
        long = usage.melt(id_vars="time_bin", var_name="drug", value_name="share")
        long["decile"] = long["time_bin"] + 1
        st.altair_chart(charts.line_chart(long, "decile", "share", "drug", "Encounter-ID decile (earliest → latest)", "Share of encounters",
                                          y_format=".0%", order=["rosiglitazone", "pioglitazone"]), width="stretch")  # fmt: skip
        st.caption("Rosiglitazone use collapses in the last two deciles, matching the FDA's May 2007 cardiovascular safety warning; "
                   "patients shift to pioglitazone. That's a real-world practice change inside the data.")  # fmt: skip
    clock = art.tables.get("drug_clock")
    if clock is not None:
        st.dataframe(clock, hide_index=True, width="stretch",
                     column_config={"drug": "Drug", "fda_event": "FDA event", "encounters": st.column_config.NumberColumn("Encounters", format="localized"),
                                    "first_pct": st.column_config.NumberColumn("First seen (ID percentile)", format="percent"),
                                    "median_pct": None, "last_pct": st.column_config.NumberColumn("Last seen", format="percent")})  # fmt: skip
        st.caption("Troglitazone (withdrawn 2000) appears only in the first 0.1% of IDs; combination drugs approved in 2002–2006 appear only later.")

# --------------------------------------------------------------------------- #
LESSONS = {
    "none": "Reference: held-out data from the same hospitals and period. Differences here are sampling noise.",
    "older_population": "Case-mix shift. Ranking degrades, because the oldest patients are the group this model ranks worst. Calibration holds, and input drift on age is easy to spot.",
    "higher_acuity": "More prior admissions push many more patients over the unchanged threshold. Alert volume triples, and with it the care team's workload.",
    "label_shift": "Readmission becomes more common while patients look the same. AUROC doesn't move, calibration (O/E) breaks, and input-drift monitors see nothing. Only outcome monitoring catches this, 30+ days late.",
    "lab_ordering": "Strong input drift on lab counts, but this model barely uses them, so performance holds. Not every drift alarm means harm: triage alarms by feature importance.",
    "coding_change": "The domain classifier easily spots the new coding style. The impact on this model is small, but the model is now running on data it was never validated on.",
    "a1c_feed_broken": "HbA1c was already missing for most encounters, so a broken feed barely moves PSI. Pipeline failures can hide in plain sight: monitor missingness per field explicitly.",
    "elective_center": "A natural subpopulation (elective and referral admissions): a different case mix and baseline risk, much like a different hospital.",
}

with tab2:
    c1, c2 = st.columns([0.6, 0.4])
    scenario = c1.selectbox("Deployment scenario", list(SCENARIOS), index=3, format_func=SCENARIOS.get)
    severity = c2.slider("Severity", 0.0, 2.0, 1.0, 0.25, disabled=scenario in ("none", "elective_center"))
    with st.spinner("Simulating deployment and running drift detectors..."):
        res = shifted(model, scenario, severity, current_alert_rate())
    comp = res["comparison"].set_index("metric")

    def tile(col, label, key, fmt, inverse=False, help=None):
        ref, new = comp.loc[key, "reference"], comp.loc[key, "deployment"]
        col.metric(label, format(new, fmt), f"{new - ref:+{fmt[1:]}} vs. {format(ref, fmt)}", delta_color="inverse" if inverse else "normal",
                   border=True, help=help)  # fmt: skip

    c = st.columns(6)
    tile(c[0], "AUROC", "auroc", ".3f")
    tile(c[1], "Observed / expected", "o_e_ratio", ".2f", help="1.00 = calibrated.")
    tile(c[2], "Readmission rate", "prevalence", ".1%", help="Needs outcome labels, which arrive 30+ days late.")
    tile(c[3], "Alert rate", "alert_rate", ".1%", inverse=True, help="Share flagged at the unchanged threshold.")
    tile(c[4], "Sensitivity", "sensitivity", ".1%")
    c[5].metric("Unfamiliar patients", f"{res['unfamiliar_rate']:.1%}", "≈2% expected", delta_color="off", delta_arrow="off", border=True)
    st.info(LESSONS[scenario], icon=":material/lightbulb:")

    left, right = st.columns(2)
    with left:
        st.markdown("**Calibration: reference vs. deployment**")
        st.altair_chart(charts.two_series_calibration(res["calibration"], float(np.ceil(res["max_risk"] * 20) / 20)), width="stretch")
    with right:
        st.markdown("**Label-free drift monitoring (PSI per input)**")
        drift = res["drift"].head(12).copy()
        drift["status_label"] = drift["status"].map({"stable": "Stable (PSI < 0.1)", "moderate": "Moderate (0.1–0.25)", "major": "Major (> 0.25)"})
        drift["psi_plot"] = drift["psi"].clip(upper=1.0)
        st.altair_chart(charts.psi_chart(drift), width="stretch")
        dom = res["domain_auc"]
        st.caption(f"Domain classifier AUROC **{dom:.2f}** ({'no detectable shift' if dom < 0.55 else 'shift detected'}; 0.5 = indistinguishable). "
                   "These monitors need no outcome labels, so they work from day one.")  # fmt: skip
    show_table(res["comparison"], "Metric comparison", fmt={"reference": "{:.4f}", "deployment": "{:.4f}", "change": "{:+.4f}"})

takeaway(
    "Validate the way the model will be used: train on the past, test on the future. After deployment, monitor "
    "**inputs** (PSI, domain classifier, unfamiliar-patient rate: immediate), **outputs** (mean risk, alert volume: "
    "immediate) and **outcomes** (calibration, AUROC: delayed). Each failure on this page is invisible to at least one of them."
)
