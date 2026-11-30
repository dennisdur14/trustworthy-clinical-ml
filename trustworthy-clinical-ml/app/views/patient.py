import numpy as np
import pandas as pd
import streamlit as st

import charts
from common import calib, context_line, current_model, current_threshold, page_header, test
from compute import los_intervals, patient_shap
from clinml import config, decision
from clinml import uncertainty as unc

model = current_model()
t, cal = test(), calib()
thr = current_threshold()

page_header("Patient view", "One prediction, plus what you need to decide whether to trust it")
context_line()

risk = t[f"risk_{model}"].to_numpy()
order = np.argsort(-risk)
near = np.argsort(np.abs(risk - thr))
picks: dict[int, str] = {}
for i in order[:5]:
    picks[int(i)] = "highest risk"
for i in near[:5]:
    picks.setdefault(int(i), "near the threshold")
for i in np.flatnonzero(t["unfamiliar"].to_numpy())[:4]:
    picks.setdefault(int(i), "unfamiliar case")
for i in order[-3:]:
    picks.setdefault(int(i), "lowest risk")


def _label(i: int) -> str:
    r = t.iloc[i]
    return f"Encounter {int(r[config.ID_COL])} · {r['age_group']} · {r['gender']} · risk {risk[i]:.0%} · {picks[i]}"


c1, c2 = st.columns([0.72, 0.28])
i = c1.selectbox("Patient (held-out test set)", list(picks), format_func=_label)
confidence = c2.select_slider("Confidence for prediction sets", [0.7, 0.8, 0.9], value=0.8)
row = t.iloc[i]
p_i = float(risk[i])

yc, pc = cal[config.TARGET].to_numpy(), cal[f"risk_{model}"].to_numpy()
sets = unc.label_conditional_sets(pc, yc, np.array([p_i]), confidence)
set_label = unc.set_labels(sets)[0]
th = unc.label_conditional_thresholds(pc, yc, confidence)
unfamiliar = bool(row["unfamiliar"])
action = decision.action_policy(sets, np.array([unfamiliar]))[0]

c = st.columns(4)
c[0].metric("Predicted 30-day readmission risk", f"{p_i:.1%}", f"{p_i - yc.mean():+.1%} vs. average patient", delta_color="inverse", border=True)
c[1].metric("Risk percentile", f"{(risk < p_i).mean():.0%}", border=True, help="Share of test patients with lower predicted risk.")
c[2].metric(f"Prediction set ({confidence:.0%})", set_label, border=True,
            help=f"Readmission is ruled out below {th['rule_out_below']:.1%}; 'no readmission' is ruled out above {th['rule_in_above']:.1%}.")  # fmt: skip
c[3].metric("Unfamiliarity", f"{row['unfamiliarity']:.0%}", "outside training data" if unfamiliar else "within training data",
            delta_color="inverse" if unfamiliar else "off", border=True,
            help="Percentile of the PCA novelty score among calibration patients. Above the 99th percentile = unfamiliar.")  # fmt: skip

REASONS = {
    "Abstain (unfamiliar case)": (
        f"This patient is more unusual than {row['unfamiliarity']:.0%} of calibration patients. The model's error rate for "
        "patients like this is unknown, so the score should not drive the decision: a clinician decides without it."
    ),
    "Call": f"Risk {p_i:.1%} is above {th['rule_in_above']:.1%}, so 'no readmission' is no longer plausible at {confidence:.0%} confidence.",
    "No call": f"Risk {p_i:.1%} is below {th['rule_out_below']:.1%}, so readmission is ruled out at {confidence:.0%} confidence.",
    "Defer to clinician": (
        f"Both outcomes remain plausible (risk between {th['rule_out_below']:.1%} and {th['rule_in_above']:.1%}). "
        "Gather more information (e.g. an HbA1c test if none was done) or leave it to clinical judgement."
    ),
}
icon = {"Call": ":material/call:", "No call": ":material/check:", "Defer to clinician": ":material/help:",
        "Abstain (unfamiliar case)": ":material/block:"}[action]  # fmt: skip
box = {"Call": st.warning, "No call": st.success, "Defer to clinician": st.info, "Abstain (unfamiliar case)": st.error}[action]
box(f"**Suggested action: {action}.** {REASONS[action]}", icon=icon)
st.caption(
    f"Under the simpler alert-budget rule (call everyone with risk ≥ {thr:.1%}) this patient would "
    f"{'be called' if p_i >= thr else 'not be called'}. The conformal policy adds the 'defer' and 'abstain' options."
)

left, right = st.columns([0.6, 0.4])
with left:
    st.markdown("**Why this score? (SHAP, log-odds)**")
    shp = patient_shap(model, int(row[config.ID_COL]))
    contrib = shp["by_source"]
    df = pd.DataFrame({"feature": contrib.index, "shap": contrib.to_numpy()})
    df = df.reindex(df["shap"].abs().sort_values(ascending=False).index).head(10)
    df["display"] = [f"{config.FEATURE_LABELS.get(f, f)} = {row[f]:g}" if isinstance(row[f], (int, float, np.integer, np.floating))
                     else f"{config.FEATURE_LABELS.get(f, f)} = {row[f]}" for f in df["feature"]]  # fmt: skip
    st.altair_chart(charts.contribution_chart(df), width="stretch")
    st.caption("Contributions describe the model's reasoning, not causes. They add up to the predicted log-odds.")
with right:
    st.markdown("**Patient summary**")
    facts = {
        "Age group": row["age_group"], "Sex": row["gender"], "Race": row["race"], "Insurance": row["insurance"],
        "Admission type": row["admission_type"], "Admission source": row["admission_source"],
        "Discharged to": row["discharge_disposition"], "Primary diagnosis": row["diag_1_cat"],
        "Inpatient stays, prior year": int(row["number_inpatient"]), "ED visits, prior year": int(row["number_emergency"]),
        "Length of stay (days)": int(row["time_in_hospital"]), "Medications": int(row["num_medications"]),
        "HbA1c": row["A1Cresult"], "Insulin": row["insulin"],
    }  # fmt: skip
    st.dataframe(pd.DataFrame({"": list(facts), "Value": [str(v) for v in facts.values()]}), hide_index=True, width="stretch")
    iv = los_intervals(0.9, "gamma").iloc[i]
    st.metric("Length of stay predicted at admission", f"{iv['pred']:.1f} days", f"90% interval {iv['lower']:.0f}–{iv['upper']:.0f} days",
              delta_color="off", delta_arrow="off", border=True, help="Regression model using admission-time information only, with MAPIE conformal intervals.")  # fmt: skip

with st.expander("What actually happened (test data are retrospective)"):
    st.markdown(f"This patient **{'was' if row[config.TARGET] == 1 else 'was not'}** readmitted within 30 days and stayed "
                f"{int(row['time_in_hospital'])} days.")  # fmt: skip
