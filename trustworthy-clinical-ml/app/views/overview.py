import pandas as pd
import streamlit as st

from common import (MODEL_LABELS, context_line, current_alert_rate, current_model, current_threshold, get_artifacts,
                    status_badge, test)  # fmt: skip
from compute import DIMENSIONS, bootstrap_table, scorecard
from clinml import config
from clinml import evaluation as ev

art = get_artifacts()
model = current_model()
t = test()
y, p = t[config.TARGET].to_numpy(), t[f"risk_{model}"].to_numpy()
thr = current_threshold()
m = ev.classification_metrics(y, p, thr)
boot = bootstrap_table(model).set_index("metric")

st.title("When is this prediction trustworthy enough to act on?")
st.caption("Clinical ML safety dashboard · 30-day readmission risk for inpatients with diabetes · Diabetes 130-US Hospitals, 1999–2008")
context_line()
st.markdown(f"**Intended use.** {art.metrics['intended_use']}")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("AUROC", f"{m['auroc']:.3f}", border=True,
          help=f"95% CI {boot.loc['auroc', 'ci_low']:.3f}–{boot.loc['auroc', 'ci_high']:.3f} (patient-level bootstrap). 0.5 = chance.")  # fmt: skip
c2.metric("AUPRC", f"{m['auprc']:.3f}", f"{m['auprc'] / m['prevalence']:.1f}× base rate", delta_color="off", delta_arrow="off", border=True,
          help=f"Average precision. A random model scores the base rate ({m['prevalence']:.1%}).")
c3.metric("Observed / expected", f"{m['o_e_ratio']:.2f}", border=True, help="Readmissions observed ÷ predicted. 1.00 is ideal.")
c4.metric("Sensitivity", f"{m['sensitivity']:.0%}", border=True, help=f"Readmitted patients flagged when the top {current_alert_rate():.0%} are called.")
c5.metric("PPV", f"{m['ppv']:.0%}", f"1 in {m['number_needed_to_evaluate']:.1f} calls", delta_color="off", delta_arrow="off", border=True,
          help="Positive predictive value: the share of flagged patients who are readmitted within 30 days.")

st.subheader("Trust report card")
st.caption("Eight dimensions of trustworthiness, each checked automatically for the selected model and alert budget.")
checks = scorecard(model, current_alert_rate())
counts = pd.Series([c["status"] for c in checks]).value_counts()
st.markdown(" · ".join(f"**{counts.get(s, 0)}** {lbl}" for s, lbl in [("pass", "passed"), ("warn", "need review"), ("fail", "failed"), ("info", "notes")]))

left, right = st.columns(2)
for i, (dim, question) in enumerate(DIMENSIONS):
    col = left if i % 2 == 0 else right
    with col.container(border=True):
        st.markdown(f"**{i + 1}. {dim}**  \n:gray[{question}]")
        for c in [c for c in checks if c["dimension"] == dim]:
            a, b = st.columns([0.24, 0.76])
            with a:
                status_badge(c["status"])
            b.markdown(f"**{c['check']}**  \n{c['detail']}")
        page = next((c["page"] for c in checks if c["dimension"] == dim), None)
        if page:
            st.page_link(page, label="See the evidence", icon=":material/arrow_forward:")

with st.expander("Model card", icon=":material/description:"):
    hp = art.metrics["hyperparameters"][model]
    st.markdown(
        f"""
- **Model:** {MODEL_LABELS[model]} in a scikit-learn Pipeline (impute → {'scale → ' if model == 'logreg' else ''}one-hot → model)
- **Inputs:** {len(config.NUMERIC_FEATURES)} numeric + {len(config.CATEGORICAL_FEATURES)} categorical features available at discharge
- **Audited but not used as inputs:** race and insurance
- **Hyperparameters:** `{", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in hp.items())}`
- **Operating point:** risk ≥ {thr:.1%} (top {current_alert_rate():.0%} of the calibration split)
- **Out of scope:** children and adolescents (under 1% of training data), non-diabetic admissions, decisions to deny or ration care,
  and any setting outside 1999–2008 US hospitals without re-validation
- **Built:** {art.metrics['created_utc']} · scikit-learn {art.metrics['versions']['scikit-learn']} · XGBoost {art.metrics['versions']['xgboost']}
"""
    )
    flow = pd.DataFrame(art.metrics["cohort_flow"])
    st.dataframe(flow, hide_index=True, width="stretch")
