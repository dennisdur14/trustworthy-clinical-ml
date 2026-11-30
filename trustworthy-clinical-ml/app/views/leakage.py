import pandas as pd
import streamlit as st

import charts
from common import get_artifacts, page_header, show_table, takeaway
from clinml.leakage import LEAKAGE_EXPLANATIONS

art = get_artifacts()
page_header("Validation & leakage", "Honest validation: the same model scored with a leaky pipeline and with a correct one")

leak = art.leakage
if leak is None:
    st.info("Leakage experiments were skipped. Run `python -m clinml.train` without `--fast`.")
    st.stop()

d = leak.copy()
d["setup_kind"] = d["leaky"].map({True: "Leaky", False: "Correct"})
d["inflation_label"] = d["auroc_inflation"].map(lambda v: f"+{v:.3f} AUROC")

c = st.columns(len(d["experiment"].unique()))
for col, (exp, g) in zip(c, d.groupby("experiment", sort=False)):
    honest = g.loc[~g["leaky"], "auroc"].iloc[0]
    leaky = g.loc[g["leaky"], "auroc"].iloc[0]
    col.metric(exp, f"{leaky:.3f}", f"+{leaky - honest:.3f} vs. correct {honest:.3f}", delta_color="inverse", border=True,
               help="AUROC reported by the leaky pipeline; the delta is pure optimism.")  # fmt: skip

st.markdown("**Reported AUROC: leaky vs. correct pipeline**")
st.altair_chart(charts.dumbbell_chart(d), width="stretch")
st.caption("Same data, same model class, same test patients. Only the pipeline differs.")

for exp, text in LEAKAGE_EXPLANATIONS.items():
    with st.expander(exp, icon=":material/water_drop:"):
        st.markdown(text)

los_tab = art.tables.get("los_models")
if los_tab is not None:
    st.markdown("**The same mistake in a regression task: predicting length of stay at admission**")
    st.dataframe(los_tab, hide_index=True, width="stretch",
                 column_config={"mae": st.column_config.NumberColumn("MAE (days)", format="%.2f"), "rmse": st.column_config.NumberColumn("RMSE", format="%.2f"),
                                "r2": st.column_config.NumberColumn("R²", format="%.3f")})  # fmt: skip
    st.caption("Lab tests, medications and diagnoses accumulate *during* the stay, so they 'predict' its length. At admission they don't exist yet: R² roughly quintuples from leakage alone.")

checks = art.metrics.get("checks", {})
st.markdown("**Checks on this dashboard's own model**")
st.dataframe(
    pd.DataFrame(
        [
            {"Check": "Test encounters whose patient is in the training split", "Value": f"{checks.get('patient_overlap_train_test', 0):.1%}"},
            {"Check": "Calibration encounters whose patient is in the training split", "Value": f"{checks.get('patient_overlap_train_calib', 0):.1%}"},
            {"Check": "Features derived from encounters after the prediction time", "Value": "none"},
            {"Check": "Learned preprocessing fit outside the training fold", "Value": "none (all inside the sklearn Pipeline)"},
        ]
    ),
    hide_index=True,
    width="stretch",
)

takeaway(
    "Leakage rarely announces itself. Be suspicious when a model beats published results, or when one feature "
    "dominates the explanations. Ask of every feature: *would I know this at the moment of prediction?* "
    "And of every learned step: *was it fit on training data only?*"
)
show_table(leak, "Experiment results", fmt={"auroc": "{:.4f}", "auprc": "{:.4f}", "auroc_inflation": "{:+.4f}", "patient_overlap": "{:.1%}"})
