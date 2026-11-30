"""Clinical ML Safety Dashboard - entry point.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Clinical ML Safety Dashboard", page_icon=":material/health_and_safety:", layout="wide")

from common import MODEL_LABELS, get_artifacts  # noqa: E402

art = get_artifacts()  # trains on first run if artifacts/ is empty

pages = {
    "Summary": [
        st.Page("views/overview.py", title="Trust report card", icon=":material/health_and_safety:", default=True),
        st.Page("views/patient.py", title="Patient view", icon=":material/person_search:"),
    ],
    "Before modeling": [
        st.Page("views/problem_validity.py", title="Problem validity", icon=":material/rule:"),
    ],
    "Modeling": [
        st.Page("views/performance.py", title="Performance & calibration", icon=":material/monitoring:"),
        st.Page("views/leakage.py", title="Validation & leakage", icon=":material/water_drop:"),
    ],
    "After a prediction": [
        st.Page("views/generalization.py", title="Generalization & shift", icon=":material/swap_horiz:"),
        st.Page("views/uncertainty.py", title="Uncertainty & risk control", icon=":material/target:"),
        st.Page("views/explainability.py", title="Interpretability", icon=":material/psychology:"),
        st.Page("views/fairness.py", title="Subgroup reliability", icon=":material/diversity_3:"),
    ],
    "Prediction → action": [
        st.Page("views/decision.py", title="Decision support", icon=":material/call_split:"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### Controls")
    st.radio("Model", options=list(MODEL_LABELS), format_func=MODEL_LABELS.get, key="model_key", horizontal=True,
             help="Every page evaluates the selected model.")  # fmt: skip
    st.slider(
        "Alert budget: % of discharges flagged",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
        key="alert_rate",
        help="The care team can call a fixed share of patients. The matching risk threshold is chosen on the calibration split, never on test.",
    )
    st.divider()
    m = art.metrics
    st.caption(
        f"Data: {m['dataset']}. Target: {m['target']}. Artifacts built {m['created_utc'][:10]} "
        f"({'tuned' if m.get('tuned') else 'default'} hyperparameters)."
    )
    st.caption("A portfolio project for education. Not a medical device; not for clinical use.")

nav.run()
