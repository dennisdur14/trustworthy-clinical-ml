import numpy as np
import pandas as pd
import streamlit as st

import charts
from common import (MODEL_LABELS, context_line, current_alert_rate, current_model, current_threshold, get_artifacts, page_header, pct,
                    show_table, takeaway, test, threshold_for)  # fmt: skip
from compute import bootstrap_table
from clinml import config
from clinml import evaluation as ev

model = current_model()
t = test()
y = t[config.TARGET].to_numpy()
thr = current_threshold()

page_header("Performance & calibration", "Discrimination, calibration, operating point, and clinical utility on held-out patients")
context_line()

compare = st.toggle("Compare both models", value=True)
models = list(MODEL_LABELS) if compare else [model]
models = sorted(models, key=lambda k: list(MODEL_LABELS).index(k))

# --- Operating point tiles ------------------------------------------------- #
m = ev.classification_metrics(y, t[f"risk_{model}"], thr)
c = st.columns(6)
c[0].metric("Sensitivity", pct(m["sensitivity"], 0), border=True, help="Readmitted patients who get flagged.")
c[1].metric("Specificity", pct(m["specificity"], 0), border=True, help="Non-readmitted patients who are not flagged.")
c[2].metric("PPV", pct(m["ppv"], 0), border=True, help="Flagged patients who are readmitted within 30 days.")
c[3].metric("NPV", pct(m["npv"], 1), border=True, help="Unflagged patients who are not readmitted.")
c[4].metric("Alerts / 100 patients", f"{100 * m['alert_rate']:.0f}", border=True, help="Alert burden at this threshold on the test split.")
c[5].metric("Hits / 100 alerts", f"{100 * m['ppv']:.0f}", border=True, help="Flagged patients who are readmitted within 30 days, per 100 alerts.")

# --- ROC & PR -------------------------------------------------------------- #
roc_frames, pr_frames, ops = [], [], []
for k in models:
    pk = t[f"risk_{k}"].to_numpy()
    roc_frames.append(ev.roc_points(y, pk).assign(model=MODEL_LABELS[k]))
    pr_frames.append(ev.pr_points(y, pk).assign(model=MODEL_LABELS[k]))
    tk = threshold_for(k, current_alert_rate())
    mk = ev.threshold_metrics(y, pk, tk)
    ops.append({"model": MODEL_LABELS[k], "fpr": 1 - mk["specificity"], "tpr": mk["sensitivity"]})
left, right = st.columns(2)
with left:
    st.markdown("**ROC curve**")
    st.altair_chart(charts.roc_chart(pd.concat(roc_frames), pd.DataFrame(ops)), width="stretch")
    st.caption("Diamonds mark the current operating point. The diagonal is a coin flip.")
with right:
    st.markdown("**Precision–recall curve**")
    st.altair_chart(charts.pr_chart(pd.concat(pr_frames), y.mean()), width="stretch")
    st.caption("With an 11% base rate, PR curves show the cost of false alarms more honestly than ROC.")

# --- Calibration ---------------------------------------------------------- #
cal = pd.concat([ev.calibration_table(y, t[f"risk_{k}"]).assign(model=MODEL_LABELS[k]) for k in models])
max_risk = float(np.ceil(max(cal["ci_high"].max(), cal["predicted"].max()) * 20) / 20)
left, right = st.columns(2)
with left:
    st.markdown("**Calibration (reliability diagram)**")
    st.altair_chart(charts.calibration_chart(cal, max_risk), width="stretch")
    s = ev.classification_metrics(y, t[f"risk_{model}"])
    st.caption(
        f"{MODEL_LABELS[model]}: O/E {s['o_e_ratio']:.2f}, calibration intercept {s['calibration_intercept']:+.2f}, "
        f"slope {s['calibration_slope']:.2f}, ECE {s['ece']:.3f}. Points on the diagonal mean the predicted risk can be read literally."
    )
with right:
    st.markdown("**Predicted risk by outcome**")
    hist = pd.DataFrame({"risk": t[f"risk_{model}"], "outcome": np.where(y == 1, "Readmitted <30d", "Not readmitted")})
    st.altair_chart(charts.risk_histogram(hist, thr), width="stretch")
    st.caption("Heavy overlap between the two distributions is why no threshold can be both sensitive and precise.")

# --- Threshold trade-offs & decision curve --------------------------------- #
thresholds = np.round(np.linspace(0.02, 0.6, 59), 3)
tc = ev.threshold_curve(y, t[f"risk_{model}"], thresholds)
long = tc.melt(id_vars="threshold", value_vars=["sensitivity", "ppv", "alert_rate"], var_name="metric", value_name="value")
long["metric"] = long["metric"].map({"sensitivity": "Sensitivity", "ppv": "PPV", "alert_rate": "Alert rate"})
dca = []
for k in models:
    nb = ev.net_benefit_curve(y, t[f"risk_{k}"], np.round(np.linspace(0.02, 0.5, 49), 3))
    dca.append(nb[["threshold", "model"]].rename(columns={"model": "net_benefit"}).assign(strategy=MODEL_LABELS[k]))
nb = ev.net_benefit_curve(y, t[f"risk_{model}"], np.round(np.linspace(0.02, 0.5, 49), 3))
dca.append(nb[["threshold", "treat_all"]].rename(columns={"treat_all": "net_benefit"}).assign(strategy="Treat all"))
dca.append(nb[["threshold", "treat_none"]].rename(columns={"treat_none": "net_benefit"}).assign(strategy="Treat none"))
dca = pd.concat(dca)
left, right = st.columns(2)
with left:
    st.markdown(f"**Threshold trade-offs ({MODEL_LABELS[model]})**")
    st.altair_chart(charts.threshold_chart(long, thr), width="stretch")
    st.caption("Lowering the threshold catches more readmissions but every call becomes less likely to matter.")
with right:
    st.markdown("**Decision curve (net benefit)**")
    st.altair_chart(charts.decision_curve_chart(dca, thr, y_max=float(y.mean()) + 0.01), width="stretch")
    st.caption("A model is useful only where its curve is above both 'treat all' and 'treat none'.")

takeaway(
    "Report discrimination **and** calibration **and** utility. Two models with the same AUROC can differ in "
    "calibration, and a model can rank patients well yet add no net benefit at the threshold a clinic would use."
)

# --- Tables ---------------------------------------------------------------- #
rows = []
for k in models:
    b = bootstrap_table(k).set_index("metric")
    for metric in ["auroc", "auprc", "brier", "o_e_ratio"]:
        rows.append({"Model": MODEL_LABELS[k], "Metric": metric.upper().replace("_", "/").replace("O/E/RATIO", "O/E"),
                     "Estimate": b.loc[metric, "estimate"], "95% CI low": b.loc[metric, "ci_low"], "95% CI high": b.loc[metric, "ci_high"]})  # fmt: skip
show_table(pd.DataFrame(rows), "Metrics with 95% patient-level bootstrap CIs", fmt={"Estimate": "{:.4f}", "95% CI low": "{:.4f}", "95% CI high": "{:.4f}"})
cm = pd.DataFrame({"": ["Readmitted <30d", "Not readmitted"], "Flagged": [m["tp"], m["fp"]], "Not flagged": [m["fn"], m["tn"]]})
show_table(cm, f"Confusion matrix at threshold {thr:.1%}")
show_table(tc, "Threshold table", fmt={c: "{:.3f}" for c in tc.columns if tc[c].dtype.kind == "f"})

los_tab = get_artifacts().tables.get("los_models")
if los_tab is not None:
    show_table(los_tab, "Regression model: length of stay at admission (MAE / RMSE in days)", fmt={"mae": "{:.2f}", "rmse": "{:.2f}", "r2": "{:.3f}"})
