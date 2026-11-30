"""Proxy targets: when the label is not the thing you care about.

Obermeyer et al. (Science, 2019) studied a commercial algorithm used for about
200 million US patients. It predicted future *health-care cost* as a proxy
for *health need*. Black patients generated lower costs at the same level of
illness, because of unequal access to care. So at the same risk score they
were considerably sicker, and they were under-enrolled in a care-management
program. Changing the label (not the features or the model) fixed most of it.

The readmission dataset has no cost data, so this module simulates a
population with a known ground truth and lets you vary the *access gap*:
    need      ~ chronic conditions (what we want to target)
    cost      = f(need) x access   (what is cheap to measure and predict)
Both models below are "race-blind": group membership is never a feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["age", "hba1c", "systolic_bp", "creatinine", "bmi", "prior_visits", "prior_cost"]
LABELS = {
    "cost_next_year": "Proxy label: next-year cost",
    "chronic_next_year": "Direct label: next-year active chronic conditions",
}


def simulate_population(
    n: int = 20000,
    access_gap: float = 0.3,
    group_b_share: float = 0.3,
    need_gap: float = 0.15,
    random_state: int = 0,
) -> pd.DataFrame:
    """Synthetic patients with a known health need and an access-distorted cost.

    access_gap     how much less care (and cost) group B receives at equal need (0-0.6)
    need_gap       group B's higher baseline disease burden (log-rate scale)
    """
    rng = np.random.default_rng(random_state)
    group_b = rng.random(n) < group_b_share
    age = np.clip(rng.normal(52, 14, n), 18, 90)

    rate = 1.4 * np.exp(0.025 * (age - 52) + need_gap * group_b)
    chronic_now = rng.poisson(rate)
    hba1c = 5.4 + 0.45 * chronic_now + rng.normal(0, 0.8, n)
    sbp = 118 + 3.5 * chronic_now + rng.normal(0, 12, n)
    creat = 0.8 + 0.12 * chronic_now + rng.gamma(2, 0.08, n)
    bmi = 27 + 0.8 * chronic_now + rng.normal(0, 4.5, n)

    access = np.where(group_b, 1 - access_gap, 1.0) * rng.lognormal(0, 0.25, n)
    prior_visits = rng.poisson(0.5 + 1.1 * chronic_now * access)
    prior_cost = (300 + 1400 * chronic_now) * access * rng.lognormal(0, 0.5, n)

    chronic_next = chronic_now + rng.poisson(0.25 + 0.05 * chronic_now)
    cost_next = (300 + 1500 * chronic_next) * access * rng.lognormal(0, 0.5, n)

    return pd.DataFrame(
        {
            "group": np.where(group_b, "Group B (less access)", "Group A"),
            "age": age.round(0),
            "hba1c": hba1c.round(1),
            "systolic_bp": sbp.round(0),
            "creatinine": creat.round(2),
            "bmi": bmi.round(1),
            "prior_visits": prior_visits,
            "prior_cost": prior_cost.round(0),
            "chronic_next_year": chronic_next,
            "cost_next_year": cost_next.round(0),
        }
    )


def run_experiment(
    n: int = 20000,
    access_gap: float = 0.3,
    capacity: float = 0.03,
    group_b_share: float = 0.3,
    random_state: int = 0,
) -> dict[str, pd.DataFrame]:
    """Train one model per label, enrol the top `capacity` fraction, compare.

    Returns
    -------
    enrollment : per label, share of group B among enrolled + mean need by group
    curves     : mean true need by risk-score percentile and group
                 (Obermeyer et al., Fig. 1)
    """
    pop = simulate_population(n, access_gap, group_b_share, random_state=random_state)
    # An independent stream: reusing `random_state` here would replay the draws that
    # assigned groups, putting every group-B patient in the training half.
    rng = np.random.default_rng([random_state, 1])
    is_train = rng.random(len(pop)) < 0.5
    train, test = pop[is_train], pop[~is_train].copy()

    enroll_rows, curve_frames = [], []
    for label, label_name in LABELS.items():
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=random_state)
        target = np.log1p(train[label]) if label == "cost_next_year" else train[label]
        model.fit(train[FEATURES], target)
        score = model.predict(test[FEATURES])
        pct = pd.Series(score).rank(pct=True).to_numpy()
        enrolled = pct > 1 - capacity
        test_label = test.assign(percentile=pct, enrolled=enrolled)

        is_b = test_label["group"].str.startswith("Group B")
        need_cut = test_label["chronic_next_year"].quantile(1 - capacity)
        truly_high = test_label["chronic_next_year"] >= need_cut
        enroll_rows.append(
            {
                "label": label_name,
                "share_group_b_enrolled": float(is_b[enrolled].mean()),
                "share_group_b_population": float(is_b.mean()),
                "share_group_b_highest_need": float(is_b[truly_high].mean()),
                "need_enrolled_group_a": float(test_label.loc[enrolled & ~is_b, "chronic_next_year"].mean()),
                "need_enrolled_group_b": float(test_label.loc[enrolled & is_b, "chronic_next_year"].mean()),
                "n_enrolled": int(enrolled.sum()),
            }
        )
        bins = np.minimum((pct * 20).astype(int), 19)
        curve = (
            test_label.assign(bin=bins)
            .groupby(["bin", "group"], observed=True)["chronic_next_year"]
            .agg(["mean", "size"])
            .reset_index()
        )
        curve["percentile"] = (curve["bin"] + 0.5) * 5
        curve["label"] = label_name
        curve_frames.append(curve)

    return {
        "population": pop,
        "enrollment": pd.DataFrame(enroll_rows),
        "curves": pd.concat(curve_frames, ignore_index=True).rename(columns={"mean": "mean_chronic_conditions", "size": "n"}),
    }
