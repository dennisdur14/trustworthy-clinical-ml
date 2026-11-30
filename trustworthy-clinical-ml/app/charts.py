"""Altair chart builders. Marks follow one spec: 2px lines, >=8px dots with a
surface ring, thin bars with 4px rounded ends, recessive axes, hover tooltips.
Colour follows the entity (each model or group keeps its hue on every page).

Streamlit renders Altair with autosize "fit", so `height` is the *total* height
(legend and axes included). `_rows()` sizes categorical charts so every row
keeps its label.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from common import palette

H = 340  # default height for continuous charts


def _rows(n: int, per: int = 34, extra: int = 110) -> int:
    return int(extra + per * max(n, 1))


def _legend(title=None):
    return alt.Legend(orient="top", title=title, symbolStrokeWidth=2, symbolOpacity=1, labelLimit=260)


def _ycat(field: str, order: list, limit: int = 260) -> alt.Y:
    return alt.Y(f"{field}:N", sort=order, title=None, axis=alt.Axis(labelLimit=limit, labelOverlap=False, labelPadding=6))


def model_color(field: str = "model", domain=("Logistic regression", "XGBoost")):
    p = palette()
    rng = {"Logistic regression": p["s1"], "XGBoost": p["s2"]}
    return alt.Color(f"{field}:N", scale=alt.Scale(domain=list(domain), range=[rng[d] for d in domain]), legend=_legend())


def _hover_layer(base: alt.Chart, x, y, color, tooltip: list, name: str) -> alt.LayerChart:
    """Invisible large hit-targets + a highlighted dot at the nearest point."""
    p = palette()
    sel = alt.selection_point(name=name, on="pointerover", nearest=True, empty=False, clear="pointerout")
    targets = base.mark_circle(size=300, opacity=0).encode(x=x, y=y, tooltip=tooltip).add_params(sel)
    dot = base.mark_circle(size=80, stroke=p["surface"], strokeWidth=2).encode(
        x=x, y=y, color=color, opacity=alt.condition(sel, alt.value(1), alt.value(0)), tooltip=tooltip
    )
    return alt.layer(targets, dot)


def _vrules(values: dict, p: dict, top: int = 6, bottom: bool = False) -> list:
    """Thin vertical reference rules with small labels stacked at the top (or bottom)."""
    layers = []
    for k, (label, x) in enumerate(values.items()):
        d = pd.DataFrame({"x": [x], "label": [label]})
        y = alt.expr(f"height - {10 + 14 * k}") if bottom else top + 14 * k
        layers.append(alt.Chart(d).mark_rule(color=p["muted"], strokeWidth=1).encode(x="x:Q"))
        layers.append(alt.Chart(d).mark_text(align="left", dx=4, y=y, color=p["muted"], fontSize=11).encode(x="x:Q", text="label:N"))
    return layers


# --------------------------------------------------------------------------- #
# Performance
# --------------------------------------------------------------------------- #


def roc_chart(curves: pd.DataFrame, op_points: pd.DataFrame) -> alt.LayerChart:
    p = palette()
    domain = tuple(dict.fromkeys(curves["model"]))
    color = model_color(domain=domain)
    x = alt.X("fpr:Q", title="False-positive rate (1 − specificity)", scale=alt.Scale(domain=[0, 1]))
    y = alt.Y("tpr:Q", title="Sensitivity", scale=alt.Scale(domain=[0, 1]))
    tooltip = [alt.Tooltip("model:N", title="Model"), alt.Tooltip("threshold:Q", title="Threshold", format=".1%"),
               alt.Tooltip("tpr:Q", title="Sensitivity", format=".1%"), alt.Tooltip("fpr:Q", title="False-positive rate", format=".1%")]  # fmt: skip
    diag = alt.Chart(pd.DataFrame({"fpr": [0, 1], "tpr": [0, 1]})).mark_line(color=p["axis"], strokeWidth=1).encode(x=x, y=y)
    base = alt.Chart(curves)
    lines = base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(x=x, y=y, color=color)
    ops = alt.Chart(op_points).mark_point(shape="diamond", filled=True, size=140, stroke=p["surface"], strokeWidth=2).encode(
        x=x, y=y, color=color, tooltip=[alt.Tooltip("model:N", title="Operating point")]
    )
    return alt.layer(diag, lines, _hover_layer(base, x, y, color, tooltip, "roc"), ops).properties(height=H)


def pr_chart(curves: pd.DataFrame, prevalence: float) -> alt.LayerChart:
    p = palette()
    color = model_color(domain=tuple(dict.fromkeys(curves["model"])))
    x = alt.X("recall:Q", title="Sensitivity (recall)", scale=alt.Scale(domain=[0, 1]))
    y = alt.Y("precision:Q", title="Positive predictive value (precision)", scale=alt.Scale(domain=[0, 1]))
    tooltip = [alt.Tooltip("model:N", title="Model"), alt.Tooltip("threshold:Q", title="Threshold", format=".1%"),
               alt.Tooltip("recall:Q", title="Sensitivity", format=".1%"), alt.Tooltip("precision:Q", title="PPV", format=".1%")]  # fmt: skip
    base = alt.Chart(curves)
    lines = base.mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
    ref = alt.Chart(pd.DataFrame({"y": [prevalence], "x": [1.0], "label": [f"no-skill baseline ({prevalence:.1%})"]}))
    ref_rule = ref.mark_rule(color=p["muted"], strokeWidth=1).encode(y="y:Q")
    ref_text = ref.mark_text(align="right", dx=-4, dy=-7, color=p["muted"], fontSize=11).encode(y="y:Q", x="x:Q", text="label:N")
    return alt.layer(ref_rule, ref_text, lines, _hover_layer(base, x, y, color, tooltip, "pr")).properties(height=H)


def calibration_chart(table: pd.DataFrame, max_risk: float) -> alt.LayerChart:
    p = palette()
    color = model_color(domain=tuple(dict.fromkeys(table["model"])))
    dom = [0, max_risk]
    x = alt.X("predicted:Q", title="Mean predicted risk (decile)", scale=alt.Scale(domain=dom), axis=alt.Axis(format="%"))
    y = alt.Y("observed:Q", title="Observed readmission rate", scale=alt.Scale(domain=dom), axis=alt.Axis(format="%"))
    tooltip = [alt.Tooltip("model:N", title="Model"), alt.Tooltip("predicted:Q", title="Mean predicted", format=".1%"),
               alt.Tooltip("observed:Q", title="Observed", format=".1%"), alt.Tooltip("ci_low:Q", title="95% CI low", format=".1%"),
               alt.Tooltip("ci_high:Q", title="95% CI high", format=".1%"), alt.Tooltip("n:Q", title="Patients", format=",")]  # fmt: skip
    diag = alt.Chart(pd.DataFrame({"predicted": dom, "observed": dom})).mark_line(color=p["axis"], strokeWidth=1).encode(x=x, y=y)
    base = alt.Chart(table)
    err = base.mark_rule(strokeWidth=2, opacity=0.45).encode(x=x, y="ci_low:Q", y2="ci_high:Q", color=color)
    line = base.mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
    pts = base.mark_circle(size=70, stroke=p["surface"], strokeWidth=2, opacity=1).encode(x=x, y=y, color=color, tooltip=tooltip)
    return alt.layer(diag, err, line, pts).properties(height=H)


def threshold_chart(df: pd.DataFrame, current: float, label: str = "current threshold") -> alt.LayerChart:
    """df: threshold, metric, value (long)."""
    p = palette()
    order = ["Sensitivity", "PPV", "Alert rate"]
    color = alt.Color("metric:N", scale=alt.Scale(domain=order, range=[p["s1"], p["s2"], p["s3"]]), legend=_legend())
    x = alt.X("threshold:Q", title="Risk threshold", axis=alt.Axis(format="%"))
    y = alt.Y("value:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]))
    tooltip = [alt.Tooltip("metric:N", title="Metric"), alt.Tooltip("threshold:Q", format=".1%", title="Threshold"),
               alt.Tooltip("value:Q", format=".1%", title="Value")]  # fmt: skip
    base = alt.Chart(df)
    lines = base.mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
    return alt.layer(*_vrules({label: current}, p), lines, _hover_layer(base, x, y, color, tooltip, "thr")).properties(height=H)


def decision_curve_chart(df: pd.DataFrame, current: float, y_max: float, label: str = "threshold") -> alt.LayerChart:
    """df: threshold, strategy, net_benefit (long)."""
    p = palette()
    rng = {"Logistic regression": p["s1"], "XGBoost": p["s2"], "Treat all": p["muted"], "Treat none": p["axis"]}
    domain = [s for s in rng if s in set(df["strategy"])]
    color = alt.Color("strategy:N", scale=alt.Scale(domain=domain, range=[rng[s] for s in domain]), legend=_legend())
    x = alt.X("threshold:Q", title="Threshold probability (how many false alarms one catch is worth)", axis=alt.Axis(format="%"))
    y = alt.Y("net_benefit:Q", title="Net benefit", scale=alt.Scale(domain=[-0.01, y_max], clamp=True))
    tooltip = [alt.Tooltip("strategy:N", title="Strategy"), alt.Tooltip("threshold:Q", format=".1%", title="Threshold"),
               alt.Tooltip("net_benefit:Q", format=".4f", title="Net benefit")]  # fmt: skip
    base = alt.Chart(df)
    lines = base.mark_line(strokeWidth=2, clip=True).encode(x=x, y=y, color=color)
    return alt.layer(*_vrules({label: current}, p), lines, _hover_layer(base, x, y, color, tooltip, "dca")).properties(height=H)


def risk_histogram(df: pd.DataFrame, current: float, rules: dict | None = None) -> alt.LayerChart:
    """df: risk, outcome. Share of each outcome group per 2-point risk bin (frequency polygons)."""
    p = palette()
    order = ["Not readmitted", "Readmitted <30d"]
    color = alt.Color("outcome:N", scale=alt.Scale(domain=order, range=[p["s1"], p["s2"]]), legend=_legend())
    bins = np.arange(0, 0.72, 0.02)
    d = df.assign(bin=np.clip(np.floor(df["risk"] / 0.02) * 0.02, 0, 0.7))
    counts = d.groupby(["outcome", "bin"]).size().rename("n").reset_index()
    full = pd.MultiIndex.from_product([order, np.round(bins, 2)], names=["outcome", "bin"]).to_frame(index=False)
    counts["bin"] = counts["bin"].round(2)
    h = full.merge(counts, how="left").fillna({"n": 0})
    h["share"] = h["n"] / h.groupby("outcome")["n"].transform("sum")
    h["mid"] = h["bin"] + 0.01
    x = alt.X("mid:Q", title="Predicted risk", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.7]))
    y = alt.Y("share:Q", title="Share of patients in outcome group", axis=alt.Axis(format="%"))
    tooltip = [alt.Tooltip("outcome:N", title="Outcome"), alt.Tooltip("bin:Q", title="Risk from", format=".0%"),
               alt.Tooltip("share:Q", title="Share", format=".1%")]  # fmt: skip
    base = alt.Chart(h)
    lines = base.mark_line(strokeWidth=2, interpolate="monotone").encode(x=x, y=y, color=color)
    return alt.layer(*_vrules({"threshold": current, **(rules or {})}, p), lines,
                     _hover_layer(base, x, y, color, tooltip, "hist")).properties(height=300)  # fmt: skip


# --------------------------------------------------------------------------- #
# Subgroups and categorical comparisons
# --------------------------------------------------------------------------- #


def dot_ci_chart(df: pd.DataFrame, value: str, lo: str, hi: str, ref: float | None, title: str, fmt: str = ".2f",
                 domain=None) -> alt.LayerChart:  # fmt: skip
    """One dot + CI per group. Hollow dots flag groups too small to trust."""
    p = palette()
    y = _ycat("label", list(df["label"]))
    scale = alt.Scale(domain=domain, zero=False) if domain else alt.Scale(zero=False)
    tooltip = [alt.Tooltip("group:N", title="Group"), alt.Tooltip("n:Q", title="Patients", format=","),
               alt.Tooltip(f"{value}:Q", title=title, format=fmt), alt.Tooltip(f"{lo}:Q", title="95% CI low", format=fmt),
               alt.Tooltip(f"{hi}:Q", title="95% CI high", format=fmt)]  # fmt: skip
    base = alt.Chart(df)
    layers = []
    if ref is not None:
        layers.append(alt.Chart(pd.DataFrame({"x": [ref]})).mark_rule(color=p["muted"], strokeWidth=1).encode(x="x:Q"))
    layers += [
        base.mark_rule(strokeWidth=2, color=p["s1"], opacity=0.6).encode(x=alt.X(f"{lo}:Q", scale=scale, title=title), x2=f"{hi}:Q", y=y),
        base.mark_point(size=110, strokeWidth=2, color=p["s1"], opacity=1).encode(
            x=alt.X(f"{value}:Q", scale=scale, title=title), y=y,
            fill=alt.condition("datum.small", alt.value(p["surface"]), alt.value(p["s1"])), tooltip=tooltip,
        ),
    ]  # fmt: skip
    return alt.layer(*layers).properties(height=_rows(len(df)))


def paired_dot_chart(df: pd.DataFrame, series_order: list[str], title: str, fmt: str = ".1%", ref: float | None = None) -> alt.LayerChart:
    """df: label, series, value. Dots per group joined by a hairline (dumbbell)."""
    p = palette()
    order = list(dict.fromkeys(df["label"]))
    color = alt.Color("series:N", scale=alt.Scale(domain=series_order, range=[p["s1"], p["s2"], p["s3"]][: len(series_order)]), legend=_legend())
    y = _ycat("label", order)
    x = alt.X("value:Q", title=title, axis=alt.Axis(format="%" if "%" in fmt else None))
    tooltip = [alt.Tooltip("label:N", title="Group"), alt.Tooltip("series:N", title="Metric"), alt.Tooltip("value:Q", format=fmt, title="Value")]
    base = alt.Chart(df)
    layers = []
    if ref is not None:
        layers.append(alt.Chart(pd.DataFrame({"x": [ref]})).mark_rule(color=p["muted"], strokeWidth=1).encode(x="x:Q"))
    layers += [
        base.mark_line(color=p["axis"], strokeWidth=1).encode(x=x, y=y, detail="label:N"),
        base.mark_circle(size=100, stroke=p["surface"], strokeWidth=2, opacity=1).encode(x=x, y=y, color=color, tooltip=tooltip),
    ]
    return alt.layer(*layers).properties(height=_rows(len(order)))


# --------------------------------------------------------------------------- #
# Explanations
# --------------------------------------------------------------------------- #


def importance_chart(df: pd.DataFrame, title: str = "Mean |SHAP| (log-odds)") -> alt.Chart:
    p = palette()
    return (
        alt.Chart(df)
        .mark_bar(size=16, cornerRadiusEnd=4, color=p["s1"])
        .encode(
            y=_ycat("label", list(df["label"])),
            x=alt.X("mean_abs_shap:Q", title=title),
            tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("mean_abs_shap:Q", format=".3f", title="Mean |SHAP|")],
        )
        .properties(height=_rows(len(df), per=28, extra=70))
    )


def beeswarm_chart(df: pd.DataFrame, order: list[str]) -> alt.LayerChart:
    p = palette()
    color = alt.condition(
        "isValid(datum.value_pct)",
        alt.Color("value_pct:Q", scale=alt.Scale(domain=[0, 1], range=p["seq"]),
                  legend=alt.Legend(title="Feature value (percentile)", orient="top", format="%", gradientLength=160)),
        alt.value(p["neutral"]),
    )  # fmt: skip
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=p["axis"], strokeWidth=1).encode(x="x:Q")
    pts = (
        alt.Chart(df)
        .transform_calculate(jitter="sqrt(-2*log(random()))*cos(2*PI*random())")
        .mark_circle(size=14, opacity=0.75)
        .encode(
            y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False, grid=False)),
            x=alt.X("shap:Q", title="SHAP value (impact on log-odds of readmission)"),
            yOffset=alt.YOffset("jitter:Q", scale=alt.Scale(domain=[-4, 4])),
            color=color,
            tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("value:N", title="Value"),
                     alt.Tooltip("shap:Q", format="+.3f", title="SHAP")],  # fmt: skip
        )
    )
    return alt.layer(zero, pts).properties(height=_rows(len(order), per=32, extra=120))


def contribution_chart(df: pd.DataFrame) -> alt.LayerChart:
    """Local explanation: diverging bars, red raises risk, blue lowers it."""
    p = palette()
    d = df.assign(direction=np.where(df["shap"] >= 0, "Raises risk", "Lowers risk"))
    color = alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[p["increase"], p["decrease"]]), legend=_legend())
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=p["axis"], strokeWidth=1).encode(x="x:Q")
    bars = alt.Chart(d).mark_bar(size=16, cornerRadiusEnd=4).encode(
        y=_ycat("display", list(d["display"]), limit=320),
        x=alt.X("shap:Q", title="Contribution to log-odds of readmission"),
        color=color,
        tooltip=[alt.Tooltip("display:N", title="Feature"), alt.Tooltip("shap:Q", format="+.3f", title="SHAP")],
    )
    return alt.layer(zero, bars).properties(height=_rows(len(d), per=30, extra=110))


def rank_range_chart(df: pd.DataFrame) -> alt.LayerChart:
    """Explanation stability: mean rank (dot) and best-worst rank (bar) per feature."""
    p = palette()
    y = _ycat("label", list(df["label"]))
    x_scale = alt.Scale(domain=[0.5, float(df["worst_rank"].max()) + 0.5])
    tooltip = [alt.Tooltip("label:N", title="Feature"), alt.Tooltip("mean_rank:Q", format=".1f", title="Mean rank"),
               alt.Tooltip("best_rank:Q", title="Best rank"), alt.Tooltip("worst_rank:Q", title="Worst rank")]  # fmt: skip
    base = alt.Chart(df)
    return alt.layer(
        base.mark_rule(strokeWidth=3, color=p["s1"], opacity=0.45).encode(
            x=alt.X("best_rank:Q", title="Importance rank across refits (1 = most important)", scale=x_scale, axis=alt.Axis(tickMinStep=1, format="d")),
            x2="worst_rank:Q", y=y),  # fmt: skip
        base.mark_circle(size=100, color=p["s1"], stroke=p["surface"], strokeWidth=2, opacity=1).encode(x=alt.X("mean_rank:Q", scale=x_scale), y=y, tooltip=tooltip),
    ).properties(height=_rows(len(df), per=28, extra=70))


# --------------------------------------------------------------------------- #
# Uncertainty, decisions, leakage, shift, proxy
# --------------------------------------------------------------------------- #

SET_ORDER = ["Low risk {0}", "Uncertain {0,1}", "High risk {1}", "Atypical {}"]
ACTION_ORDER = ["Call", "No call", "Defer to clinician", "Abstain (unfamiliar case)"]


def _segmented(df: pd.DataFrame, cat: str, order: list[str], colors: list[str], row_field: str, row_order: list[str], title: str,
               neutral_cat: str) -> alt.LayerChart:  # fmt: skip
    """Tall segmented bars (one per row): parts of a whole, share printed inside when it fits."""
    p = palette()
    d = df.assign(_o=df[cat].map({c: i for i, c in enumerate(order)})).sort_values([row_field, "_o"])
    d["start"] = d.groupby(row_field)["share"].cumsum() - d["share"]
    d["end"] = d["start"] + d["share"]
    color = alt.Color(f"{cat}:N", scale=alt.Scale(domain=order, range=colors), legend=_legend(title), sort=order)
    y = _ycat(row_field, row_order, limit=200)
    bars = alt.Chart(d).mark_bar(size=26, stroke=p["surface"], strokeWidth=2, cornerRadius=4).encode(
        y=y, x=alt.X("start:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])), x2="end:Q", color=color,
        tooltip=[alt.Tooltip(f"{row_field}:N", title="Group"), alt.Tooltip(f"{cat}:N", title=title), alt.Tooltip("share:Q", format=".1%", title="Share"),
                 alt.Tooltip("n:Q", format=",", title="Patients")],
    )  # fmt: skip
    ink = alt.condition(f"datum['{cat}'] == '{neutral_cat}'", alt.value(p["on_neutral"]), alt.value("#ffffff"))
    text = alt.Chart(d).transform_filter("datum.share >= 0.08").mark_text(align="left", dx=6, fontSize=11, fontWeight="bold").encode(
        y=y, x="start:Q", text=alt.Text("share:Q", format=".0%"), color=ink
    )
    return alt.layer(bars, text).properties(height=_rows(len(row_order), per=40, extra=90))


def set_composition_chart(df: pd.DataFrame, order_groups: list[str]) -> alt.LayerChart:
    p = palette()
    return _segmented(df, "set", SET_ORDER, [p["decrease"], p["neutral"], p["increase"], p["serious"]], "group", order_groups,
                      "Prediction set", "Uncertain {0,1}")  # fmt: skip


def action_bar(df: pd.DataFrame) -> alt.LayerChart:
    p = palette()
    d = df.rename(columns={"patients": "n"}).assign(row="All test patients")
    return _segmented(d, "action", ACTION_ORDER, [p["increase"], p["decrease"], p["neutral"], p["serious"]], "row", ["All test patients"],
                      "Action", "Defer to clinician")  # fmt: skip


def dumbbell_chart(df: pd.DataFrame) -> alt.LayerChart:
    """df: experiment, setup_kind (Correct/Leaky), auroc, inflation_label."""
    p = palette()
    order = list(dict.fromkeys(df["experiment"]))
    color = alt.Color("setup_kind:N", scale=alt.Scale(domain=["Correct", "Leaky"], range=[p["s1"], p["s2"]]), legend=_legend())
    y = _ycat("experiment", order, limit=220)
    x = alt.X("auroc:Q", title="Test AUROC", scale=alt.Scale(zero=False, padding=30))
    base = alt.Chart(df)
    line = base.mark_line(color=p["axis"], strokeWidth=2).encode(x=x, y=y, detail="experiment:N")
    dots = base.mark_circle(size=160, stroke=p["surface"], strokeWidth=2, opacity=1).encode(
        x=x, y=y, color=color,
        tooltip=[alt.Tooltip("experiment:N"), alt.Tooltip("setup:N", title="Setup"), alt.Tooltip("auroc:Q", format=".3f", title="AUROC")],
    )  # fmt: skip
    labels = base.transform_filter("datum.setup_kind == 'Leaky'").mark_text(align="left", dx=12, fontSize=12, color=p["text"]).encode(
        x=x, y=y, text=alt.Text("inflation_label:N")
    )
    return alt.layer(line, dots, labels).properties(height=_rows(len(order), per=56, extra=100))


def psi_chart(df: pd.DataFrame) -> alt.LayerChart:
    p = palette()
    domain = ["Stable (PSI < 0.1)", "Moderate (0.1–0.25)", "Major (> 0.25)"]
    color = alt.Color("status_label:N", scale=alt.Scale(domain=domain, range=[p["good"], p["warning"], p["critical"]]), legend=_legend("Drift"))
    bars = alt.Chart(df).mark_bar(size=14, cornerRadiusEnd=4).encode(
        y=_ycat("label", list(df["label"]), limit=240),
        x=alt.X("psi_plot:Q", title="Population stability index (PSI, capped at 1)"),
        color=color,
        tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("psi:Q", format=".3f", title="PSI"),
                 alt.Tooltip("status_label:N", title="Status"), alt.Tooltip("p_value:Q", format=".2g", title="Test p-value")],  # fmt: skip
    )
    rules = alt.Chart(pd.DataFrame({"x": [0.1, 0.25]})).mark_rule(color=p["muted"], strokeWidth=1).encode(x="x:Q")
    return alt.layer(rules, bars).properties(height=_rows(len(df), per=26, extra=100))


def two_series_calibration(table: pd.DataFrame, max_risk: float) -> alt.LayerChart:
    """Reference vs deployment reliability curves."""
    p = palette()
    dom = [0, max_risk]
    color = alt.Color("dataset:N", scale=alt.Scale(domain=["Reference", "Deployment"], range=[p["s1"], p["s2"]]), legend=_legend())
    x = alt.X("predicted:Q", title="Mean predicted risk", scale=alt.Scale(domain=dom), axis=alt.Axis(format="%"))
    y = alt.Y("observed:Q", title="Observed rate", scale=alt.Scale(domain=dom, clamp=True), axis=alt.Axis(format="%"))
    diag = alt.Chart(pd.DataFrame({"predicted": dom, "observed": dom})).mark_line(color=p["axis"], strokeWidth=1).encode(x=x, y=y)
    base = alt.Chart(table)
    tooltip = [alt.Tooltip("dataset:N"), alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("observed:Q", format=".1%"), alt.Tooltip("n:Q", format=",")]
    return alt.layer(
        diag,
        base.mark_line(strokeWidth=2).encode(x=x, y=y, color=color),
        base.mark_circle(size=70, stroke=p["surface"], strokeWidth=2, opacity=1).encode(x=x, y=y, color=color, tooltip=tooltip),
    ).properties(height=H)


def proxy_chart(df: pd.DataFrame, cutoff_pct: float) -> alt.FacetChart:
    p = palette()
    groups = ["Group A", "Group B (less access)"]
    color = alt.Color("group:N", scale=alt.Scale(domain=groups, range=[p["s1"], p["s2"]]), legend=_legend())
    x = alt.X("percentile:Q", title="Algorithm risk-score percentile", scale=alt.Scale(domain=[0, 100]))
    y = alt.Y("mean_chronic_conditions:Q", title="Mean active chronic conditions (true need)")
    tooltip = [alt.Tooltip("group:N"), alt.Tooltip("percentile:Q", format=".0f", title="Percentile"),
               alt.Tooltip("mean_chronic_conditions:Q", format=".2f", title="Mean conditions"), alt.Tooltip("n:Q", title="Patients")]  # fmt: skip
    base = alt.Chart().encode(x=x, y=y, color=color)
    layer = alt.layer(
        alt.Chart().mark_rect(opacity=0.12, color=p["muted"]).encode(x=alt.datum(cutoff_pct), x2=alt.datum(100)),
        base.mark_line(strokeWidth=2),
        base.mark_circle(size=60, stroke=p["surface"], strokeWidth=2, opacity=1).encode(tooltip=tooltip),
        data=df,
    ).properties(height=300, width=330)
    return layer.facet(column=alt.Column("label:N", title=None, header=alt.Header(labelFontSize=13, labelLimit=400)))


def line_chart(df: pd.DataFrame, x: str, y: str, series: str | None, x_title: str, y_title: str, order=None,
               y_format: str | None = None, x_format: str | None = None, rules: dict | None = None,
               y_domain=None, height: int = 280, integer_x: bool = True) -> alt.LayerChart:  # fmt: skip
    """Lines (+ hover) for up to three series; colour follows the series name.
    `rules`: {"label": x_value} for vertical rules; {"y:label": y_value} for horizontal ones."""
    p = palette()
    if series:
        order = order or list(dict.fromkeys(df[series]))
        color = alt.Color(f"{series}:N", scale=alt.Scale(domain=order, range=[p["s1"], p["s2"], p["s3"]][: len(order)]), legend=_legend())
    else:
        color = alt.value(p["s1"])
    x_axis = alt.Axis(format=x_format or ("d" if integer_x else None), tickMinStep=1 if integer_x else None)
    xe = alt.X(f"{x}:Q", title=x_title, axis=x_axis)
    ye = alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format=y_format) if y_format else alt.Axis(),
               scale=alt.Scale(domain=y_domain, zero=False) if y_domain else alt.Scale(zero=False))  # fmt: skip
    tooltip = ([alt.Tooltip(f"{series}:N")] if series else []) + [alt.Tooltip(f"{x}:Q", title=x_title, format=x_format or ""),
                                                                    alt.Tooltip(f"{y}:Q", title=y_title, format=y_format or ".3f")]  # fmt: skip
    base = alt.Chart(df)
    layers = []
    vr = {k: v for k, v in (rules or {}).items() if not k.startswith("y:")}
    for k, v in (rules or {}).items():
        if k.startswith("y:"):
            layers.append(alt.Chart(pd.DataFrame({"v": [v]})).mark_rule(color=p["muted"], strokeWidth=1).encode(y="v:Q"))
    layers += _vrules(vr, p) if vr else []
    layers += [
        base.mark_line(strokeWidth=2).encode(x=xe, y=ye, color=color),
        base.mark_circle(size=60, stroke=p["surface"], strokeWidth=2, opacity=1).encode(x=xe, y=ye, color=color, tooltip=tooltip),
    ]
    return alt.layer(*layers).properties(height=height)


def value_curve_chart(df: pd.DataFrame, cost_thr: float, current: float) -> alt.LayerChart:
    p = palette()
    x = alt.X("threshold:Q", title="Intervene for everyone with risk above…", axis=alt.Axis(format="%"))
    y = alt.Y("net_value_per_100:Q", title="Net value per 100 discharges ($)", axis=alt.Axis(format="$,.0f"))
    tooltip = [alt.Tooltip("threshold:Q", format=".0%", title="Threshold"), alt.Tooltip("calls_per_100:Q", format=".1f", title="Interventions / 100"),
               alt.Tooltip("readmissions_prevented_per_100:Q", format=".2f", title="Readmissions prevented / 100"),
               alt.Tooltip("net_value_per_100:Q", format="$,.0f", title="Net value / 100")]  # fmt: skip
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=p["axis"], strokeWidth=1).encode(y="y:Q")
    base = alt.Chart(df)
    rules = _vrules({"cost-based threshold": min(cost_thr, 0.6), "current threshold": current}, p, bottom=True)
    return alt.layer(
        zero, *rules,
        base.mark_line(strokeWidth=2, color=p["s1"]).encode(x=x, y=y),
        _hover_layer(base, x, y, alt.value(p["s1"]), tooltip, "value"),
    ).properties(height=H)  # fmt: skip
