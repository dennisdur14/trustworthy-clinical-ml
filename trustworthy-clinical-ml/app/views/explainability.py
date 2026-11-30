import numpy as np
import pandas as pd
import streamlit as st

import charts
from common import MODEL_LABELS, context_line, current_model, current_threshold, get_artifacts, page_header, show_table, takeaway
from compute import shap_frames
from clinml import config, explain

model = current_model()
other = "logreg" if model == "xgboost" else "xgboost"
art = get_artifacts()
thr = current_threshold()

page_header("Interpretability", "Which inputs drive the model, overall and for one patient (SHAP, log-odds scale)")
context_line()

with st.spinner("Computing SHAP values..."):
    fr = shap_frames(model)
    fr_other = shap_frames(other)

imp = fr["importance"].head(15)
agreement = explain.importance_agreement(fr["importance"], fr_other["importance"])
top_overlap = len(set(fr["importance"]["feature"].head(10)) & set(fr_other["importance"]["feature"].head(10)))

c1, c2, c3 = st.columns(3)
c1.metric("Strongest driver", imp["feature"].map({"number_inpatient": "Prior admissions", "discharge_disposition": "Discharge destination", "n_visits_prior_year": "Prior visits"}).fillna(imp["label"]).iloc[0], border=True, help="Top 3: " + ", ".join(imp["label"].head(3)))
c2.metric(f"Rank agreement with {MODEL_LABELS[other]}", f"{agreement:.2f}", border=True,
          help="Spearman correlation of mean |SHAP| across features. Near 1 means both models rely on the same signals.")  # fmt: skip
c3.metric("Shared top-10 features", f"{top_overlap} / 10", border=True)

left, right = st.columns(2)
with left:
    st.markdown("**Global importance**")
    st.altair_chart(charts.importance_chart(imp), width="stretch")
    st.caption("Mean absolute SHAP value per original feature (one-hot columns summed back together).")
with right:
    st.markdown("**How feature values push risk (beeswarm)**")
    order = list(fr["importance"]["label"].head(12))
    st.altair_chart(charts.beeswarm_chart(fr["beeswarm"], order), width="stretch")
    st.caption("Each dot is a patient. Right of zero raises predicted risk. Grey dots are categorical features.")

# --- Local explanation ------------------------------------------------------ #
st.subheader("Explain one patient")
sample = fr["sample"]
risk = sample[f"risk_{model}"].to_numpy()
order_idx = np.argsort(-risk)
near = np.argsort(np.abs(risk - thr))
picks = list(dict.fromkeys([*order_idx[:8], *near[:8], *order_idx[-6:]]))


def _label(i: int) -> str:
    row = sample.iloc[i]
    outcome = "readmitted <30d" if row[config.TARGET] == 1 else "not readmitted"
    kind = "highest risk" if i in order_idx[:8] else ("near threshold" if i in near[:8] else "lowest risk")
    return f"Encounter {int(row[config.ID_COL])} · risk {risk[i]:.0%} · {kind} · {outcome}"


choice = st.selectbox("Patient", picks, format_func=_label)
by_source = fr["by_source"]
contrib = by_source.iloc[choice]
raw = sample.iloc[choice]
df = pd.DataFrame({"feature": contrib.index, "shap": contrib.to_numpy()})
df["value"] = [raw[f] for f in df["feature"]]
df = df.reindex(df["shap"].abs().sort_values(ascending=False).index).head(12)
df["display"] = [
    f"{config.FEATURE_LABELS.get(f, f)} = {v:g}" if isinstance(v, (int, float, np.integer, np.floating)) else f"{config.FEATURE_LABELS.get(f, f)} = {v}"
    for f, v in zip(df["feature"], df["value"])
]

base_p = 1 / (1 + np.exp(-fr["base_value"]))
logit = fr["base_value"] + contrib.sum()
left, right = st.columns([0.62, 0.38])
with left:
    st.altair_chart(charts.contribution_chart(df), width="stretch")
with right:
    st.metric("Predicted risk", f"{1 / (1 + np.exp(-logit)):.1%}", f"{1 / (1 + np.exp(-logit)) - base_p:+.1%} vs. average patient",
              delta_color="inverse", border=True)  # fmt: skip
    st.markdown(
        f"Flagged for a follow-up call: **{'yes' if risk[choice] >= thr else 'no'}** (threshold {thr:.1%})  \n"
        f"Actual outcome: **{'readmitted within 30 days' if raw[config.TARGET] == 1 else 'not readmitted'}**"
    )
    st.caption(
        f"SHAP values add up: baseline log-odds {fr['base_value']:.2f} + contributions {contrib.sum():+.2f} = {logit:.2f}. "
        "The chart shows the 12 largest."
    )

st.subheader("Are the explanations stable?")
stab = art.tables.get("stability")
if stab is not None:
    summ = explain.stability_summary(stab).head(12)
    summ["label"] = summ["feature"].map(lambda f: config.FEATURE_LABELS.get(f, f))
    jac = explain.topk_jaccard(stab, 5)
    left, right = st.columns([0.62, 0.38])
    with left:
        st.altair_chart(charts.rank_range_chart(summ), width="stretch")
    with right:
        st.metric("Top-5 overlap across refits (Jaccard)", f"{jac:.2f}", border=True, help="1.0 = the same five features every time.")
        st.markdown(
            "XGBoost was refit on five patient-level bootstrap resamples of the training data, and global SHAP "
            "importance recomputed each time. Dots are mean ranks; bars span best to worst rank. The top drivers "
            "never move. Further down, ranks reshuffle, so a ranking like '6th vs 8th' is noise and should not be read as signal."
        )
else:
    st.caption("Run `python -m clinml.train` (without --fast) to compute explanation stability.")

takeaway(
    "SHAP explains the **model**, not the patient's biology. A large contribution means the model relies on "
    "that input, not that changing it would change the outcome. Use explanations to catch problems: an "
    "administrative field acting as a proxy for access to care, a documentation artifact, or a leaked "
    "post-discharge variable. Do not use them as clinical reasons."
)

if model == "logreg":
    coefs = explain.logreg_coefficients(art.models["logreg"])
    show_table(coefs[["feature", "coef", "odds_ratio"]].head(30), "Logistic-regression odds ratios (numeric inputs per 1 SD)",
               fmt={"coef": "{:+.3f}", "odds_ratio": "{:.2f}"})  # fmt: skip
show_table(fr["importance"][["label", "mean_abs_shap"]], "Global importance table", fmt={"mean_abs_shap": "{:.4f}"})
