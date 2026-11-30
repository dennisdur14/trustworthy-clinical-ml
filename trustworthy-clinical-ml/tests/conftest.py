"""Shared fixtures: a small synthetic table in the raw UCI schema (no download needed)."""

import numpy as np
import pandas as pd
import pytest

from clinml.features import MEDICATION_COLUMNS


def make_raw(n_patients: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_enc = rng.integers(1, 4, n_patients)
    patient = np.repeat(np.arange(1000, 1000 + n_patients), n_enc)
    n = len(patient)
    inpatient = rng.poisson(0.6, n)
    logit = -2.3 + 0.6 * inpatient + rng.normal(0, 0.5, n)
    readmit30 = rng.random(n) < 1 / (1 + np.exp(-logit))
    readmitted = np.where(readmit30, "<30", rng.choice([">30", "NO"], n, p=[0.4, 0.6]))
    codes = ["250.83", "428", "414", "786", "V57", "E888", "996", "584", "486", "715", "38", np.nan]
    df = pd.DataFrame(
        {
            "encounter_id": rng.permutation(np.arange(10_000, 10_000 + n)),
            "patient_nbr": patient,
            "race": rng.choice(["Caucasian", "AfricanAmerican", "Hispanic", "Asian", np.nan], n, p=[0.6, 0.25, 0.08, 0.04, 0.03]),
            "gender": rng.choice(["Female", "Male", "Unknown/Invalid"], n, p=[0.52, 0.47, 0.01]),
            "age": rng.choice(["[30-40)", "[50-60)", "[60-70)", "[70-80)", "[80-90)"], n),
            "weight": np.nan,
            "admission_type_id": rng.choice([1, 2, 3, 6], n),
            "discharge_disposition_id": rng.choice([1, 3, 6, 11, 13, 18], n, p=[0.6, 0.15, 0.15, 0.04, 0.02, 0.04]),
            "admission_source_id": rng.choice([1, 7, 4, 17], n),
            "time_in_hospital": rng.integers(1, 14, n),
            "payer_code": rng.choice(["MC", "MD", "SP", "HM", np.nan], n),
            "medical_specialty": rng.choice(["InternalMedicine", "Cardiology", "Surgery-General", np.nan], n),
            "num_lab_procedures": rng.integers(1, 90, n),
            "num_procedures": rng.integers(0, 6, n),
            "num_medications": rng.integers(1, 40, n),
            "number_outpatient": rng.poisson(0.4, n),
            "number_emergency": rng.poisson(0.2, n),
            "number_inpatient": inpatient,
            "diag_1": rng.choice(codes, n),
            "diag_2": rng.choice(codes, n),
            "diag_3": rng.choice(codes, n),
            "number_diagnoses": rng.integers(1, 16, n),
            "max_glu_serum": rng.choice(["None", "Norm", ">200", ">300"], n, p=[0.9, 0.04, 0.03, 0.03]),
            "A1Cresult": rng.choice(["None", "Norm", ">7", ">8"], n, p=[0.8, 0.06, 0.06, 0.08]),
            "change": rng.choice(["Ch", "No"], n),
            "diabetesMed": rng.choice(["Yes", "No"], n),
            "readmitted": readmitted,
        }
    )
    for med in MEDICATION_COLUMNS:
        df[med] = rng.choice(["No", "Steady", "Up", "Down"], n, p=[0.85, 0.1, 0.03, 0.02])
    return df


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def cohort(raw) -> pd.DataFrame:
    from clinml.data import build_cohort
    from clinml.features import engineer_features

    return engineer_features(build_cohort(raw))
