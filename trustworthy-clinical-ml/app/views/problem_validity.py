import numpy as np
import pandas as pd
import streamlit as st

import charts
from common import get_artifacts, page_header, show_table, takeaway
from clinml import config, data, proxy

art = get_artifacts()
page_header("Problem validity", "Before modelling: are we predicting the right thing, measured the right way, for the right people?")

tab1, tab2, tab3 = st.tabs(["Target & cohort", "Measurement & representation", "Proxy targets"])

# --------------------------------------------------------------------------- #
with tab1:
    st.markdown(
        "**Prediction target:** readmission to a hospital in the network within 30 days of discharge "
        "(`readmitted == '<30'`). **Prediction time:** the moment of discharge. **Decision supported:** which "
        "patients get a transitional-care follow-up call."
    )
    flow = pd.DataFrame(art.metrics["cohort_flow"])
    st.dataframe(flow, hide_index=True, width="stretch",
                 column_config={"step": "Cohort step", "encounters": st.column_config.NumberColumn("Encounters", format="localized"),
                                "patients": st.column_config.NumberColumn("Patients", format="localized"),
                                "removed": st.column_config.NumberColumn("Removed", format="localized")})  # fmt: skip
    st.markdown(
        """
**Why exclude deaths and hospice discharges?** A patient who dies cannot be readmitted. Leaving them in labels
them "not readmitted", and the model learns that being sick enough to die is *protective*.

**What the label misses**
- readmissions to hospitals outside the network (the patient is "not readmitted" in the data);
- deaths after discharge, which can also reduce readmissions;
- the difference between avoidable and unavoidable readmissions (a planned chemotherapy admission counts the same as a preventable one).

If these gaps differ between groups, for example if one group is more often readmitted elsewhere, the label is
biased before any model is trained.
"""
    )

# --------------------------------------------------------------------------- #
with tab2:
    ed = art.eval_data
    st.markdown("**Who gets measured?** HbA1c is the key test for diabetes control, yet most encounters have no result.")
    attr = st.segmented_control("Compare by", ["race", "age_group", "insurance", "admission_source"],
                                format_func=lambda a: config.FEATURE_LABELS.get(a, a.replace("_", " ").title()),
                                default="race", key="meas_attr") or "race"  # fmt: skip
    g = (
        ed.assign(measured=(ed["A1Cresult"] != "Not measured").astype(float))
        .groupby(attr)
        .agg(n=("measured", "size"), measured=("measured", "mean"), readmit=(config.TARGET, "mean"))
        .reset_index()
        .sort_values("measured", ascending=False)
    )
    g["label"] = g.apply(lambda r: f"{r[attr]}  (n={r['n']:,})", axis=1)
    g["small"] = g["n"] < 400
    g["lo"] = g["hi"] = g["measured"]
    overall = float((ed["A1Cresult"] != "Not measured").mean())
    left, right = st.columns(2)
    with left:
        st.altair_chart(charts.dot_ci_chart(g, "measured", "lo", "hi", overall, "Share with an HbA1c result", ".1%"), width="stretch")
        st.caption("The vertical line is the overall testing rate. Hollow dots are small groups.")
    with right:
        by_test = ed.assign(test=np.where(ed["A1Cresult"] == "Not measured", "Not measured", "Measured")).groupby("test")[config.TARGET].agg(["mean", "size"])
        a, b = st.columns(2)
        a.metric("Readmission rate, HbA1c measured", f"{by_test.loc['Measured', 'mean']:.1%}", border=True)
        b.metric("Readmission rate, not measured", f"{by_test.loc['Not measured', 'mean']:.1%}", border=True)
        st.markdown(
            "Whether a test was *ordered* is itself a signal: it reflects clinician concern and hospital practice, not "
            "only the patient's biology. A model can learn hospital habits instead of physiology, and those habits "
            "change between hospitals and over time."
        )

    @st.cache_data(show_spinner=False)
    def _missingness():
        raw = data.load_raw()
        cols = ["weight", "medical_specialty", "payer_code", "race", "diag_3", "diag_2", "diag_1"]
        out = pd.DataFrame({"column": cols, "missing": [float(raw[c].isna().mean()) for c in cols]})
        for c, label in (("A1Cresult", "A1Cresult (not measured)"), ("max_glu_serum", "max_glu_serum (not measured)")):
            out.loc[len(out)] = [label, float((raw[c].fillna("None") == "None").mean())]
        return out.sort_values("missing", ascending=False)

    st.markdown("**What's missing**")
    st.dataframe(_missingness(), hide_index=True, width="stretch",
                 column_config={"missing": st.column_config.ProgressColumn("Missing or not measured", format="percent", min_value=0, max_value=1)})  # fmt: skip
    st.caption("Weight (97% missing) is dropped. Specialty and insurance are kept with an explicit 'Missing' level, because missingness may itself be informative.")

# --------------------------------------------------------------------------- #
with tab3:
    st.markdown(
        "A care-management program can enrol the sickest few percent of patients. Health *need* is hard to "
        "measure, so a common shortcut is to predict next year's **cost** (Obermeyer et al., *Science* 2019). "
        "Patients in **group B** have less access to care, so at the *same* level of illness they generate less "
        "cost. Neither model below sees group membership. The data are synthetic with a known ground truth."
    )
    c1, c2, c3 = st.columns(3)
    gap = c1.slider("Access gap for group B", 0.0, 0.6, 0.3, 0.05, help="How much less care group B receives at equal need.")
    capacity = c2.slider("Program capacity (% enrolled)", 1, 20, 3, 1) / 100
    share_b = c3.slider("Group B share of population", 0.1, 0.5, 0.3, 0.05)

    @st.cache_data(show_spinner=False)
    def _run(gap, capacity, share_b):
        return proxy.run_experiment(n=30000, access_gap=gap, capacity=capacity, group_b_share=share_b)

    res = _run(gap, capacity, share_b)
    enr = res["enrollment"].set_index("label")
    cost = enr.loc[proxy.LABELS["cost_next_year"]]
    need = enr.loc[proxy.LABELS["chronic_next_year"]]
    c = st.columns(4)
    c[0].metric("Group B share of enrollees, cost label", f"{cost['share_group_b_enrolled']:.0%}", border=True)
    c[1].metric("Group B share of enrollees, need label", f"{need['share_group_b_enrolled']:.0%}",
                f"{need['share_group_b_enrolled'] - cost['share_group_b_enrolled']:+.0%} by changing only the label", border=True)  # fmt: skip
    c[2].metric("Group B share of the truly sickest", f"{cost['share_group_b_highest_need']:.0%}", border=True)
    c[3].metric("Extra conditions needed by B to enrol", f"{cost['need_enrolled_group_b'] - cost['need_enrolled_group_a']:+.2f}", border=True,
                help="Mean chronic conditions of enrolled group B minus group A, under the cost label.")  # fmt: skip
    st.markdown("**At the same risk score, are both groups equally sick?**")
    st.altair_chart(charts.proxy_chart(res["curves"], 100 * (1 - capacity)), width="stretch")
    st.caption("Under the cost label, group B's line sits above group A's: at any given score, group B is sicker. The shaded band is who gets enrolled.")
    show_table(res["enrollment"], "Enrollment table", fmt={c: "{:.3f}" for c in res["enrollment"].columns if c not in ("label", "n_enrolled")})

takeaway(
    "Problem validity comes first. A perfectly accurate model of the wrong target is still wrong. Write down the "
    "decision, the prediction time, and what the label really measures before training anything."
)
