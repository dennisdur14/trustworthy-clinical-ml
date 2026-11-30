import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from clinml import evaluation as ev


@pytest.fixture(scope="module")
def calibrated():
    rng = np.random.default_rng(0)
    p = rng.beta(1.2, 8, 20000)
    y = (rng.random(len(p)) < p).astype(int)
    return y, p


def test_auroc_matches_sklearn(calibrated):
    y, p = calibrated
    assert ev.auroc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-10)


def test_calibration_of_well_calibrated_model(calibrated):
    y, p = calibrated
    intercept, slope = ev.calibration_intercept_slope(y, p)
    assert abs(intercept) < 0.1
    assert slope == pytest.approx(1.0, abs=0.1)
    assert ev.observed_expected(y, p) == pytest.approx(1.0, abs=0.05)
    assert ev.expected_calibration_error(y, p) < 0.02


def test_overconfident_model_has_slope_below_one(calibrated):
    y, p = calibrated
    logit = np.log(p / (1 - p))
    p_over = 1 / (1 + np.exp(-(2.0 * (logit - logit.mean()) + logit.mean())))  # stretched predictions
    _, slope = ev.calibration_intercept_slope(y, p_over)
    assert slope < 0.7


def test_threshold_for_alert_rate(calibrated):
    _, p = calibrated
    thr = ev.threshold_for_alert_rate(p, 0.2)
    assert np.mean(p >= thr) == pytest.approx(0.2, abs=0.005)


def test_threshold_for_sensitivity(calibrated):
    y, p = calibrated
    thr = ev.threshold_for_sensitivity(y, p, 0.8)
    assert ev.threshold_metrics(y, p, thr)["sensitivity"] >= 0.8


def test_net_benefit_reference_strategies(calibrated):
    y, p = calibrated
    nb = ev.net_benefit_curve(y, p, thresholds=np.array([0.1]))
    prev = y.mean()
    assert nb["treat_all"].iloc[0] == pytest.approx(prev - (1 - prev) * 0.1 / 0.9)
    assert nb["treat_none"].iloc[0] == 0
    assert nb["model"].iloc[0] > nb["treat_all"].iloc[0]  # an informative, calibrated model beats treat-all


def test_cluster_bootstrap_keeps_patients_whole():
    clusters = np.repeat(np.arange(50), 3)  # 50 patients x 3 encounters
    sampler = ev.ClusterBootstrap(clusters)
    idx = sampler.sample(np.random.default_rng(1))
    drawn = clusters[idx]
    _, counts = np.unique(drawn, return_counts=True)
    assert (counts % 3 == 0).all()  # every drawn patient comes with all encounters
    assert len(idx) == 150


def test_bootstrap_ci_contains_estimate(calibrated):
    y, p = calibrated
    table = ev.bootstrap_metrics(y, p, n_boot=100).set_index("metric")
    for m in ("auroc", "auprc", "brier"):
        assert table.loc[m, "ci_low"] <= table.loc[m, "estimate"] <= table.loc[m, "ci_high"]


def test_wilson_interval_bounds():
    lo, hi = ev.wilson_interval(np.array([0, 5, 10]), np.array([10, 10, 10]))
    assert (lo >= 0).all() and (hi <= 1).all() and (lo <= hi).all()
