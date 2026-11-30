import numpy as np
import pandas as pd
import streamlit as st

import charts
from common import context_line, current_model, current_threshold, page_header, show_table, takeaway, test
from compute import action_mix
from clinml import config, decision
from clinml import evaluation as ev

model = current_model()
t = test()
y, p = t[config.TARGET].to_numpy(), t[f"risk_{model}"].to_numpy()
thr = current_threshold()

page_header("Decision support", "From prediction to action: what should the care team do with a risk score?")
context_line()

st.markdown("#### 1 · What do errors cost?")
c1, c2, c3 = st.columns(3)
cost_call = c1.number_input("Cost of the intervention per patient ($)", 10, 5000, 500, 50,
                            help="E.g. a nurse follow-up call is ~$50; a transitional-care home visit program ~$500.")  # fmt: skip
cost_readmit = c2.number_input("Cost of a readmission ($)", 1000, 50000, 15000, 1000)
effect = c3.slider("Share of readmissions the intervention prevents", 0.05, 0.6, 0.2, 0.05)

t_star = decision.cost_threshold(cost_call, cost_readmit, effect)
curve = decision.value_curve(y, p, cost_call, cost_readmit, effect)
best = curve.loc[curve["net_value_per_100"].idxmax()]
at_star = decision.value_curve(y, p, cost_call, cost_readmit, effect, thresholds=np.array([t_star])).iloc[0]

c = st.columns(4)
c[0].metric("Cost-based threshold", f"{t_star:.1%}", border=True, help="cost ÷ (effectiveness × readmission cost): intervene when expected benefit beats cost.")
c[1].metric("Best threshold on test data", f"{best['threshold']:.0%}", "≈ cost-based (calibrated model)", delta_color="off", delta_arrow="off", border=True)
c[2].metric("Net value per 100 discharges", f"${at_star['net_value_per_100']:,.0f}", f"{at_star['calls_per_100']:.0f} interventions per 100", delta_color="off", delta_arrow="off", border=True)
c[3].metric("Readmissions prevented per 100", f"{at_star['readmissions_prevented_per_100']:.2f}", border=True)
st.altair_chart(charts.value_curve_chart(curve, t_star, thr), width="stretch")
st.caption(
    "Net value = readmissions prevented × readmission cost − interventions × intervention cost, using real test outcomes. "
    "A cheap call justifies a very low threshold (call almost everyone); an expensive program justifies only the riskiest. "
    "The threshold follows from the costs, not from the model."
)

st.markdown("#### 2 · When should the model *not* decide?")
conf = st.select_slider("Confidence for prediction sets", [0.7, 0.8, 0.9], value=0.8)
mix = action_mix(model, conf)
st.altair_chart(charts.action_bar(mix), width="stretch")
show = mix.rename(columns={"action": "Action", "patients": "Patients", "share": "Share", "readmission_rate": "Readmitted within 30 days",
                           "share_of_all_readmissions": "Share of all readmissions"})[["Action", "Patients", "Share", "Readmitted within 30 days", "Share of all readmissions"]]  # fmt: skip
st.dataframe(show, hide_index=True, width="stretch",
             column_config={"Patients": st.column_config.NumberColumn(format="localized"), "Share": st.column_config.NumberColumn(format="percent"), "Readmitted within 30 days": st.column_config.NumberColumn(format="percent"),
                            "Share of all readmissions": st.column_config.NumberColumn(format="percent")})  # fmt: skip
st.markdown(
    """
**Policy:** *abstain* when the patient is unfamiliar to the model → *call* when the class-conditional prediction set is
{readmitted} → *no call* when it is {not readmitted} → otherwise *defer* to a clinician, who may request more
information (for example an HbA1c test when none was done).

**Do not use the model at all when:** input-drift monitors fire (see *Generalization*); the patient is outside the intended
population (children, non-diabetic admissions); or the requirement cannot be guaranteed (for example PPV ≥ 25%; see
*Risk control*).
"""
)

st.markdown("#### 3 · Is the model better than simple strategies?")
nb = ev.net_benefit_curve(y, p, np.round(np.linspace(0.02, 0.5, 49), 3))
dca = pd.concat([
    nb[["threshold", "model"]].rename(columns={"model": "net_benefit"}).assign(strategy="XGBoost" if model == "xgboost" else "Logistic regression"),
    nb[["threshold", "treat_all"]].rename(columns={"treat_all": "net_benefit"}).assign(strategy="Treat all"),
    nb[["threshold", "treat_none"]].rename(columns={"treat_none": "net_benefit"}).assign(strategy="Treat none"),
])  # fmt: skip
st.altair_chart(charts.decision_curve_chart(dca, t_star, y_max=float(y.mean()) + 0.01, label="cost-based threshold"), width="stretch")
st.caption("Decision-curve analysis: the model adds value only where its curve is above both 'treat all' and 'treat none'. The line marks the cost-based threshold.")

takeaway(
    "A model produces information; people decide. The same 18% risk justifies a $50 call but not a $5,000 program. "
    "The safest action is sometimes to request more information, defer to a human, abstain, or not use the model."
)
show_table(curve, "Value by threshold", fmt={"threshold": "{:.2f}", "calls_per_100": "{:.1f}", "readmissions_prevented_per_100": "{:.2f}", "net_value_per_100": "${:,.0f}"})
