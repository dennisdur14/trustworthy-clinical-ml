import pandas as pd
import streamlit as st

import charts
from common import ATTRIBUTE_LABELS, context_line, current_alert_rate, current_model, page_header, show_table, takeaway
from compute import subgroup_report
from clinml import fairness

model = current_model()
page_header("Subgroup reliability", "Does the model work equally well, and treat patients consistently, across patient groups?")
context_line()

c1, c2 = st.columns([0.5, 0.5])
attribute = c1.segmented_control(
    "Audit by",
    list(ATTRIBUTE_LABELS),
    format_func=ATTRIBUTE_LABELS.get,
    default="age_group",
    key="fair_attr",
)
attribute = attribute or "age_group"
min_n = c2.slider("Treat groups below this size as too small to judge", 50, 500, 200, 50)

with st.spinner("Bootstrapping subgroup metrics..."):
    rep = subgroup_report(model, current_alert_rate(), attribute).copy()
rep["low_sample_warning"] = (rep["n"] < min_n) | (rep["events"] < 20)
summary = fairness.disparity_summary(rep)

groups = rep[rep["group"] != "Overall"].copy()
groups["small"] = groups["low_sample_warning"]
groups["label"] = groups.apply(lambda r: f"{r['group']}  (n={r['n']:,}{', too small' if r['small'] else ''})", axis=1)
groups = groups.sort_values("auroc", ascending=False)
overall = rep[rep["group"] == "Overall"].iloc[0]

if summary.get("groups_compared", 0) >= 2:
    c = st.columns(5)
    c[0].metric("AUROC gap", f"{summary['auroc_gap']:.3f}", border=True,
                help=f"Best minus worst group (worst: {summary['worst_auroc_group']}). Groups that are too small are excluded.")  # fmt: skip
    c[1].metric("Sensitivity gap", f"{summary['tpr_gap']:.1%}", border=True,
                help="Equal opportunity: difference in the share of readmitted patients who get flagged.")  # fmt: skip
    c[2].metric("FPR gap", f"{summary['fpr_gap']:.1%}", border=True,
                help="Together with the sensitivity gap this is equalized odds.")  # fmt: skip
    c[3].metric("Selection-rate ratio", f"{summary['selection_rate_ratio']:.2f}", border=True,
                help="Lowest ÷ highest share of patients flagged. Below 0.80 fails the 'four-fifths' rule of thumb.")  # fmt: skip
    c[4].metric("O/E range", f"{summary['o_e_min']:.2f}–{summary['o_e_max']:.2f}", border=True,
                help="Observed ÷ expected readmissions per group. Above 1: risk under-estimated for that group.")  # fmt: skip
else:
    st.warning("Fewer than two groups are large enough to compare. Lower the size cut-off to see them.")

left, right = st.columns(2)
with left:
    st.markdown("**Discrimination by group (AUROC, 95% CI)**")
    st.altair_chart(charts.dot_ci_chart(groups, "auroc", "auroc_ci_low", "auroc_ci_high", overall["auroc"], "AUROC", ".3f"), width="stretch")
    st.caption("The vertical line is the overall AUROC. Hollow dots are groups too small to judge; note their wide intervals.")
with right:
    st.markdown("**Error rates at the operating point**")
    long = groups.melt(id_vars=["label"], value_vars=["tpr", "fpr"], var_name="series", value_name="value")
    long["series"] = long["series"].map({"tpr": "Sensitivity (TPR)", "fpr": "False-positive rate"})
    st.altair_chart(charts.paired_dot_chart(long, ["Sensitivity (TPR)", "False-positive rate"], "Rate", ".1%"), width="stretch")
    st.caption("Equalized odds asks for both dots to line up across groups.")

left, right = st.columns(2)
with left:
    st.markdown("**Calibration by group (observed ÷ expected)**")
    oe = groups.assign(oe_low=groups["o_e_ratio"], oe_high=groups["o_e_ratio"])
    st.altair_chart(charts.dot_ci_chart(oe, "o_e_ratio", "oe_low", "oe_high", 1.0, "Observed ÷ expected readmissions", ".2f"), width="stretch")
    st.caption("At 1.0 the predicted risk matches reality for the group. Above 1, the model under-estimates that group's risk.")
with right:
    st.markdown("**Who gets flagged vs. who is readmitted**")
    long2 = groups.melt(id_vars=["label"], value_vars=["selection_rate", "prevalence"], var_name="series", value_name="value")
    long2["series"] = long2["series"].map({"selection_rate": "Share flagged", "prevalence": "Share readmitted"})
    st.altair_chart(charts.paired_dot_chart(long2, ["Share flagged", "Share readmitted"], "Share of group", ".1%"), width="stretch")
    st.caption("Demographic parity compares the share flagged. That is a poor criterion when true readmission rates differ.")

takeaway(
    "Fairness criteria conflict: when readmission rates differ between groups, a model cannot be calibrated "
    "within every group *and* have equal error rates (Kleinberg et al., 2016). Choose the criterion that matches "
    "the harm. Here a missed readmission (a patient who needed a call and didn't get one) is the main harm, so "
    "**equal opportunity** (sensitivity parity) and **within-group calibration** matter most."
)

cols = ["group", "n", "events", "prevalence", "mean_risk", "o_e_ratio", "auroc", "auroc_ci_low", "auroc_ci_high", "auprc",
        "brier", "tpr", "fpr", "ppv", "selection_rate", "low_sample_warning"]  # fmt: skip
fmt = {c: "{:.3f}" for c in cols if c not in ("group", "n", "events", "low_sample_warning")}
show_table(rep[cols], "Full subgroup report", fmt=fmt)
