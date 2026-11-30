"""Shared state, cached loaders, and small UI helpers for the dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # works without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

from clinml import config  # noqa: E402
from clinml import evaluation as ev  # noqa: E402
from clinml.train import Artifacts, load_or_build  # noqa: E402

MODEL_LABELS = {"xgboost": "XGBoost", "logreg": "Logistic regression"}
ATTRIBUTE_LABELS = {
    "race": "Race",
    "gender": "Sex",
    "age_group": "Age group",
    "insurance": "Insurance",
    "race_x_gender": "Race × sex",
}

# --------------------------------------------------------------------------- #
# Theme-aware colour roles (validated with the dataviz palette checker against
# the app surfaces defined in .streamlit/config.toml)
# --------------------------------------------------------------------------- #
_LIGHT = {
    "surface": "#ffffff", "text": "#1d1a29", "muted": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
    "s1": "#257de0", "s2": "#f47230", "s3": "#00b894",
    "increase": "#ec4647", "decrease": "#257de0", "neutral": "#c9c6d3", "on_neutral": "#0b0b0b",
    "seq": ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"],
    "good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d",
}  # fmt: skip
_DARK = {
    "surface": "#0f0d17", "text": "#ece9f5", "muted": "#9c9aa8", "grid": "#2a2638", "axis": "#474457",
    "s1": "#338ced", "s2": "#e76624", "s3": "#00a888",
    "increase": "#eb6263", "decrease": "#338ced", "neutral": "#4a4659", "on_neutral": "#ffffff",
    "seq": ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"],
    "good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d",
}  # fmt: skip


def palette() -> dict:
    try:
        is_dark = st.context.theme.type == "dark"
    except Exception:  # noqa: BLE001 - older Streamlit without st.context.theme
        is_dark = True
    return _DARK if is_dark else _LIGHT


# --------------------------------------------------------------------------- #
# Artifacts and global controls
# --------------------------------------------------------------------------- #


@st.cache_resource(show_spinner=False)
def get_artifacts() -> Artifacts:
    with st.spinner("First run: downloading data and training models (about 1-2 minutes)..."):
        art = load_or_build(n_boot=300)
    ed = art.eval_data
    ed["race_x_gender"] = ed["race"].astype(str) + " | " + ed["gender"].astype(str)
    return art


def calib() -> pd.DataFrame:
    return get_artifacts().calib


def test() -> pd.DataFrame:
    return get_artifacts().test


def current_model() -> str:
    return st.session_state.get("model_key") or "xgboost"


def current_alert_rate() -> float:
    return st.session_state.get("alert_rate", int(config.DEFAULT_ALERT_RATE * 100)) / 100


def threshold_for(model: str, alert_rate: float) -> float:
    """Operating threshold chosen on the calibration split (never on test)."""
    return ev.threshold_for_alert_rate(calib()[f"risk_{model}"], alert_rate)


def current_threshold() -> float:
    return threshold_for(current_model(), current_alert_rate())


def risk_col(model: str | None = None) -> str:
    return f"risk_{model or current_model()}"


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def context_line() -> None:
    """One line restating the global controls that scope every chart on the page."""
    st.caption(
        f"Model **{MODEL_LABELS[current_model()]}** · operating point: flag the top "
        f"**{current_alert_rate():.0%}** of discharges (risk ≥ **{current_threshold():.1%}**, set on the "
        f"calibration split) · evaluated on **{len(test()):,}** held-out test encounters"
    )


def show_table(df: pd.DataFrame, label: str = "Show data table", fmt: dict | None = None) -> None:
    with st.expander(label):
        st.dataframe(df.style.format(fmt or {}, na_rep="–") if fmt else df, hide_index=True, width="stretch")


def pct(x: float, digits: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}%}"


def num(x: float, digits: int = 3) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


STATUS_ICON = {"pass": ":material/check_circle:", "warn": ":material/warning:", "fail": ":material/cancel:", "info": ":material/info:"}
STATUS_TEXT = {"pass": "Pass", "warn": "Review", "fail": "Fail", "info": "Note"}
STATUS_BADGE_COLOR = {"pass": "green", "warn": "orange", "fail": "red", "info": "blue"}


def status_badge(status: str) -> None:
    st.badge(STATUS_TEXT[status], icon=STATUS_ICON[status], color=STATUS_BADGE_COLOR[status])


def takeaway(text: str) -> None:
    st.info(text, icon=":material/lightbulb:")
