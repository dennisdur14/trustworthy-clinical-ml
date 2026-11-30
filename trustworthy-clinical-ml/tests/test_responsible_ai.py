"""Tests for fairness, conformal prediction, leakage helpers, shift, and proxy modules."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from clinml import config, fairness, leakage, proxy, shift
from clinml import uncertainty as unc


# --------------------------------------------------------------------------- #
# Fairness
# --------------------------------------------------------------------------- #
def test_subgroup_report_detects_known_gap():
    rng = np.random.default_rng(0)
    n = 4000
    group = np.where(rng.random(n) < 0.5, "A", "B")
    y = (rng.random(n) < 0.2).astype(int)
    # informative for A, pure noise for B
    p = np.where(group == "A", 0.1 + 0.5 * y + rng.normal(0, 0.1, n), rng.uniform(0, 0.6, n)).clip(0.01, 0.99)
    rep = fairness.subgroup_report(y, p, group, threshold=0.4, n_boot=50)
    assert list(rep["group"])[0] == "Overall"
    auc = rep.set_index("group")["auroc"]
    assert auc["A"] > 0.9 and abs(auc["B"] - 0.5) < 0.08
    summary = fairness.disparity_summary(rep)
    assert summary["worst_auroc_group"] == "B"
    assert summary["auroc_gap"] > 0.3


def test_small_groups_are_flagged():
    y = np.r_[np.zeros(300), np.ones(60), np.zeros(40), np.ones(2)].astype(int)
    p = np.linspace(0.01, 0.99, len(y))
    g = np.r_[["big"] * 360, ["tiny"] * 42]
    rep = fairness.subgroup_report(y, p, g, threshold=0.5, n_boot=20).set_index("group")
    assert rep.loc["tiny", "low_sample_warning"] and not rep.loc["big", "low_sample_warning"]


# --------------------------------------------------------------------------- #
# Conformal prediction
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def binary_problem():
    rng = np.random.default_rng(0)
    n = 6000
    X = rng.normal(size=(n, 3))
    y = (rng.random(n) < 1 / (1 + np.exp(-(X[:, 0] - 2)))).astype(int)  # ~15% prevalence
    clf = LogisticRegression().fit(X[:2000], y[:2000])
    return clf, X[2000:4000], y[2000:4000], X[4000:], y[4000:]


def test_mapie_marginal_coverage(binary_problem):
    clf, Xc, yc, Xt, yt = binary_problem
    sets = unc.split_conformal_sets(clf, Xc, yc, Xt, confidence_level=0.9)
    cov = unc.coverage_table(yt, sets).iloc[0]
    assert cov["coverage"] >= 0.87


def test_label_conditional_coverage_per_class(binary_problem):
    clf, Xc, yc, Xt, yt = binary_problem
    sets = unc.label_conditional_sets(clf.predict_proba(Xc)[:, 1], yc, clf.predict_proba(Xt)[:, 1], 0.9)
    cov = unc.coverage_table(yt, sets).iloc[0]
    assert cov["coverage_readmitted"] >= 0.85 and cov["coverage_not_readmitted"] >= 0.85


def test_label_conditional_thresholds_consistent_with_sets(binary_problem):
    clf, Xc, yc, Xt, _ = binary_problem
    pc, pt = clf.predict_proba(Xc)[:, 1], clf.predict_proba(Xt)[:, 1]
    sets = unc.label_conditional_sets(pc, yc, pt, 0.9)
    th = unc.label_conditional_thresholds(pc, yc, 0.9)
    assert not sets[pt < th["rule_out_below"] - 1e-9, 1].any()  # readmission excluded below the rule-out cut-off
    assert not sets[pt > th["rule_in_above"] + 1e-9, 0].any()  # no-readmission excluded above the rule-in cut-off


def test_set_labels():
    sets = np.array([[True, False], [False, True], [True, True], [False, False]])
    assert list(unc.set_labels(sets)) == ["Low risk {0}", "High risk {1}", "Uncertain {0,1}", "Atypical {}"]


# --------------------------------------------------------------------------- #
# Leakage helpers
# --------------------------------------------------------------------------- #
def test_encounter_counts_prior_vs_total(cohort):
    out = leakage.add_encounter_counts(cohort)
    g = out.sort_values(config.ID_COL).groupby(config.GROUP_COL)
    assert (g["n_encounters_prior"].diff().dropna() == 1).all()  # strictly counts earlier encounters
    assert (out["n_encounters_total"] == out.groupby(config.GROUP_COL)[config.ID_COL].transform("count")).all()
    assert (out["n_encounters_prior"] < out["n_encounters_total"]).all()


# --------------------------------------------------------------------------- #
# Distribution shift
# --------------------------------------------------------------------------- #
def test_psi_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert shift.psi(a, a) < 1e-6
    assert shift.psi(a, a + 1.0) > 0.25


@pytest.mark.parametrize("scenario", [s for s in shift.SCENARIOS if s != "elective_center"])
def test_simulate_shift_keeps_schema(cohort, scenario):
    out = shift.simulate_shift(cohort, scenario, severity=1.0)
    assert list(out.columns) == list(cohort.columns)
    assert len(out) == len(cohort)


def test_label_shift_raises_prevalence(cohort):
    out = shift.simulate_shift(cohort, "label_shift", severity=1.5, random_state=0)
    assert out[config.TARGET].mean() > cohort[config.TARGET].mean()


def test_drift_report_flags_lab_change(cohort):
    shifted = shift.simulate_shift(cohort, "lab_ordering", severity=2.0)
    rep = shift.drift_report(cohort, shifted).set_index("feature")
    assert rep.loc["num_lab_procedures", "psi"] > rep.loc["time_in_hospital", "psi"]


# --------------------------------------------------------------------------- #
# Proxy targets
# --------------------------------------------------------------------------- #
def test_proxy_label_under_enrolls_group_b():
    res = proxy.run_experiment(n=12000, access_gap=0.5, capacity=0.05, random_state=0)
    enr = res["enrollment"].set_index("label")
    cost = enr.loc[proxy.LABELS["cost_next_year"], "share_group_b_enrolled"]
    need = enr.loc[proxy.LABELS["chronic_next_year"], "share_group_b_enrolled"]
    assert need > cost + 0.05


def test_no_access_gap_no_bias():
    res = proxy.run_experiment(n=12000, access_gap=0.0, capacity=0.05, random_state=0)
    enr = res["enrollment"].set_index("label")
    cost = enr.loc[proxy.LABELS["cost_next_year"], "share_group_b_enrolled"]
    need = enr.loc[proxy.LABELS["chronic_next_year"], "share_group_b_enrolled"]
    assert abs(need - cost) < 0.08


# --------------------------------------------------------------------------- #
# Newer modules: decision policy, PCA novelty detector, risk control, LOS
# --------------------------------------------------------------------------- #
from clinml import decision, dimred, los  # noqa: E402


def test_cost_threshold_formula():
    assert decision.cost_threshold(500, 15000, 0.2) == pytest.approx(500 / 3000)


def test_value_curve_is_zero_when_nobody_is_called():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4])
    vc = decision.value_curve(y, p, 100, 1000, 0.5, thresholds=np.array([0.9]))
    assert vc["net_value_per_100"].iloc[0] == 0


def test_action_policy_mapping():
    sets = np.array([[False, True], [True, False], [True, True], [False, False], [True, False]])
    unfamiliar = np.array([False, False, False, False, True])
    acts = list(decision.action_policy(sets, unfamiliar))
    assert acts == ["Call", "No call", "Defer to clinician", "Defer to clinician", "Abstain (unfamiliar case)"]


def test_unfamiliarity_detector_flags_outliers(cohort):
    from clinml.data import patient_split

    s = patient_split(cohort)
    det = dimred.UnfamiliarityDetector(variance=0.9, flag_quantile=0.95).fit(s.train, s.calib)
    normal = det.score(s.test)
    weird = s.test.copy()
    weird["number_inpatient"] = 40
    weird["num_medications"] = 300
    assert det.score(weird)["unfamiliar"].mean() > normal["unfamiliar"].mean() + 0.5


def test_risk_control_meets_recall_requirement(binary_problem):
    clf, Xc, yc, Xt, yt = binary_problem
    res = unc.risk_controlled_threshold(clf, Xc, yc, risk="recall", target_level=0.7, confidence_level=0.9)
    assert res["threshold"] is not None
    flagged = clf.predict_proba(Xt)[:, 1] >= res["threshold"]
    assert flagged[yt == 1].mean() >= 0.65  # guarantee holds up to sampling noise


def test_los_feature_sets_separate_leaky_variables():
    num, cat = los.feature_lists(include_in_stay=False)
    assert not set(num + cat) & set(los.IN_STAY_NUMERIC + los.IN_STAY_CATEGORICAL)
