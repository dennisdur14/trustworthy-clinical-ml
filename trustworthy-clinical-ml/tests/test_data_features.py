import numpy as np
import pandas as pd
import pytest

from clinml import config
from clinml.data import build_cohort, patient_overlap, patient_split
from clinml.features import feature_source_map, icd9_category, make_preprocessor, pretty_feature_name


@pytest.mark.parametrize(
    "code, expected",
    [
        ("250.83", "Diabetes"),
        ("250", "Diabetes"),
        ("428", "Circulatory"),
        ("786", "Respiratory"),  # symptom code folded into its organ system
        ("V57", "Supplementary (V)"),
        ("E888", "External cause (E)"),
        ("996", "Injury/poisoning"),
        ("38", "Infectious"),
        (np.nan, "Missing"),
        (None, "Missing"),
    ],
)
def test_icd9_category(code, expected):
    assert icd9_category(code) == expected


def test_cohort_excludes_death_hospice_and_invalid_sex(raw):
    cohort, flow = build_cohort(raw, return_flow=True)
    assert not cohort["discharge_disposition_id"].isin(config.EXCLUDED_DISCHARGE_IDS).any()
    assert set(cohort["gender"]) <= {"Female", "Male"}
    assert cohort[config.TARGET].isin([0, 1]).all()
    assert flow["encounters"].is_monotonic_decreasing
    assert cohort[config.ID_COL].is_monotonic_increasing  # chronological order for "prior" features


def test_engineered_features(cohort):
    num, cat = config.get_feature_lists()
    missing = [c for c in num + cat if c not in cohort.columns]
    assert not missing, missing
    assert cohort["age_years"].between(0, 100).all()
    assert (cohort["n_visits_prior_year"] == cohort[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1)).all()
    assert set(cohort["A1Cresult"]) <= {"Not measured", "Norm", ">7", ">8"}
    assert set(cohort["age_group"]) <= {"<50", "50-69", "70-79", "80+"}


def test_patient_split_is_disjoint(cohort):
    s = patient_split(cohort, calib_size=0.2, test_size=0.2)
    assert patient_overlap(s.train, s.test) == 0
    assert patient_overlap(s.train, s.calib) == 0
    assert patient_overlap(s.calib, s.test) == 0
    assert len(s.train) + len(s.calib) + len(s.test) == len(cohort)


def test_preprocessor_names_map_back_to_sources(cohort):
    num, cat = config.get_feature_lists()
    pre = make_preprocessor(num, cat, min_frequency=5).fit(cohort[num + cat])
    names = list(pre.get_feature_names_out())
    smap = feature_source_map(names, num, cat)
    assert set(smap.values()) <= set(num + cat)
    assert smap["num__age_years"] == "age_years"
    insulin_cols = [n for n in names if smap[n] == "insulin"]
    assert insulin_cols and all(n.startswith("cat__insulin_") for n in insulin_cols)
    assert pretty_feature_name("num__age_years") == "Age (years)"
    assert pretty_feature_name("cat__insulin_Up", "insulin") == "Insulin = Up"


def test_preprocessor_handles_unseen_categories(cohort):
    num, cat = config.get_feature_lists()
    pre = make_preprocessor(num, cat, min_frequency=5).fit(cohort[num + cat])
    novel = cohort[num + cat].head(3).copy()
    novel["medical_specialty"] = "Brand-new specialty"
    out = pre.transform(novel)
    assert np.isfinite(out).all()
