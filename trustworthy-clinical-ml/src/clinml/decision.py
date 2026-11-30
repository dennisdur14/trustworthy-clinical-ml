"""From prediction to action.

A model produces a probability; a care team needs a decision. The right
decision depends on what errors cost, how much the intervention helps, what
capacity exists, and how sure the model is. This module turns those inputs
into thresholds and an explicit action policy:

    unfamiliar patient          -> ABSTAIN  (model not validated for this case)
    conformal set {1}           -> CALL     (readmission is the plausible outcome)
    conformal set {0}           -> NO CALL  (readmission ruled out at the chosen confidence)
    conformal set {0,1} or {}   -> DEFER    (clinician review / gather more information)

The decision-theoretic threshold: call when the expected benefit beats the
cost, i.e. risk x effectiveness x cost_of_readmission > cost_of_call, so

    threshold* = cost_of_call / (effectiveness x cost_of_readmission)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ACTIONS = ["Call", "No call", "Defer to clinician", "Abstain (unfamiliar case)"]


def cost_threshold(cost_intervention: float, cost_event: float, effectiveness: float) -> float:
    """Risk above which intervening has positive expected value."""
    return float(cost_intervention / max(effectiveness * cost_event, 1e-9))


def value_curve(y, p, cost_intervention: float, cost_event: float, effectiveness: float, thresholds=None) -> pd.DataFrame:
    """Realised value per 100 patients if everyone above each threshold is called.

    events_prevented = effectiveness x (readmissions among those called)
    net_value        = events_prevented x cost_event - calls x cost_intervention
    """
    y = np.asarray(y)
    p = np.asarray(p)
    thresholds = np.round(np.linspace(0.0, 0.6, 61), 3) if thresholds is None else thresholds
    n = len(y)
    rows = []
    for t in thresholds:
        flag = p >= t
        calls = flag.sum()
        caught = (flag & (y == 1)).sum()
        prevented = effectiveness * caught
        rows.append(
            {
                "threshold": float(t),
                "calls_per_100": 100 * calls / n,
                "readmissions_prevented_per_100": 100 * prevented / n,
                "net_value_per_100": 100 * (prevented * cost_event - calls * cost_intervention) / n,
            }
        )
    return pd.DataFrame(rows)


def action_policy(sets: np.ndarray, unfamiliar: np.ndarray | None = None) -> np.ndarray:
    """Map conformal sets (+ unfamiliarity flags) to actions."""
    has0, has1 = sets[:, 0], sets[:, 1]
    actions = np.where(has1 & ~has0, "Call", np.where(has0 & ~has1, "No call", "Defer to clinician")).astype(object)
    if unfamiliar is not None:
        actions[np.asarray(unfamiliar, dtype=bool)] = "Abstain (unfamiliar case)"
    return actions


def policy_summary(y, actions) -> pd.DataFrame:
    """How many patients land in each action, and how often they were readmitted."""
    df = pd.DataFrame({"y": np.asarray(y), "action": np.asarray(actions)})
    out = df.groupby("action").agg(patients=("y", "size"), readmitted=("y", "sum"), readmission_rate=("y", "mean"))
    out["share"] = out["patients"] / out["patients"].sum()
    out["share_of_all_readmissions"] = out["readmitted"] / max(df["y"].sum(), 1)
    return out.reindex([a for a in ACTIONS if a in out.index]).reset_index()
