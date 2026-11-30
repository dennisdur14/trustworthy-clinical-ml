"""Project-wide constants: paths, dataset location, cohort rules, feature lists.

Everything that a teammate might want to change in one place lives here, so the
notebooks, the training script, and the dashboard always agree.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
_PACKAGE_DIR = Path(__file__).resolve().parent
_CANDIDATE_ROOT = _PACKAGE_DIR.parents[1]  # src/clinml -> repo root

if (_CANDIDATE_ROOT / "pyproject.toml").exists():
    PROJECT_ROOT = _CANDIDATE_ROOT
else:  # installed as a regular (non-editable) package
    PROJECT_ROOT = Path.cwd()

PROJECT_ROOT = Path(os.environ.get("CLINML_ROOT", PROJECT_ROOT))
DATA_DIR = Path(os.environ.get("CLINML_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = Path(os.environ.get("CLINML_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))

RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Dataset: Diabetes 130-US Hospitals for Years 1999-2008 (UCI id 296)
# Strack et al. (2014), BioMed Research International, doi:10.1155/2014/781670
# License: CC BY 4.0
# --------------------------------------------------------------------------- #
UCI_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
RAW_CSV = "diabetic_data.csv"
ID_MAPPING_CSV = "IDS_mapping.csv"

ID_COL = "encounter_id"
GROUP_COL = "patient_nbr"  # splits and CV must be grouped by patient
TARGET = "readmit_30d"  # 1 = readmitted within 30 days of discharge
POSITIVE_LABEL = "Readmitted <30d"

# Patients who died or were discharged to hospice cannot be "readmitted" in the
# usual sense. Leaving them in silently teaches the model that dying is a
# protective factor -- a label-definition problem (see docs/failure_modes.md).
EXCLUDED_DISCHARGE_IDS = {
    11: "Expired",
    13: "Hospice / home",
    14: "Hospice / medical facility",
    19: "Expired at home (hospice)",
    20: "Expired in a medical facility (hospice)",
    21: "Expired, place unknown (hospice)",
}

# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
NUMERIC_FEATURES = [
    "age_years",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "n_visits_prior_year",
    "n_meds_changed",
    "n_meds_active",
]

CATEGORICAL_FEATURES = [
    "gender",
    "admission_type",
    "admission_source",
    "discharge_disposition",
    "medical_specialty",
    "diag_1_cat",
    "diag_2_cat",
    "diag_3_cat",
    "max_glu_serum",
    "A1Cresult",
    "insulin",
    "metformin",
    "med_change",
    "diabetes_med",
]

# Attributes we audit the model on. By default they are *not* model inputs
# (except age, which is clinically relevant and enters as `age_years`).
# Whether race should ever be a model input is a discussion topic in
# notebook 06 -- flip `include_sensitive=True` in `get_feature_lists` to try it.
SENSITIVE_ATTRIBUTES = ["race", "gender", "age_group", "insurance"]
OPTIONAL_SENSITIVE_FEATURES = ["race", "insurance"]

# Human-readable labels used by the dashboard and the plots.
FEATURE_LABELS = {
    "age_years": "Age (years)",
    "time_in_hospital": "Length of stay (days)",
    "num_lab_procedures": "# lab tests",
    "num_procedures": "# procedures",
    "num_medications": "# medications",
    "number_outpatient": "# outpatient visits (prior yr)",
    "number_emergency": "# ED visits (prior yr)",
    "number_inpatient": "# inpatient stays (prior yr)",
    "number_diagnoses": "# diagnoses",
    "n_visits_prior_year": "# total visits (prior yr)",
    "n_meds_changed": "# diabetes meds changed",
    "n_meds_active": "# diabetes meds active",
    "gender": "Sex",
    "admission_type": "Admission type",
    "admission_source": "Admission source",
    "discharge_disposition": "Discharge disposition",
    "medical_specialty": "Admitting specialty",
    "diag_1_cat": "Primary diagnosis",
    "diag_2_cat": "Secondary diagnosis",
    "diag_3_cat": "Additional diagnosis",
    "max_glu_serum": "Max glucose serum",
    "A1Cresult": "HbA1c result",
    "insulin": "Insulin",
    "metformin": "Metformin",
    "med_change": "Diabetes meds changed",
    "diabetes_med": "On diabetes meds",
    "race": "Race",
    "insurance": "Insurance",
    "age_group": "Age group",
}


def get_feature_lists(include_sensitive: bool = False) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) model inputs."""
    categorical = list(CATEGORICAL_FEATURES)
    if include_sensitive:
        categorical += OPTIONAL_SENSITIVE_FEATURES
    return list(NUMERIC_FEATURES), categorical


# Hyperparameters found by `python -m clinml.train --tune` (randomised search, 25 candidates,
# patient-grouped 5-fold CV on the training split, optimising AUROC). They are the defaults so the
# dashboard can rebuild its artifacts in a few minutes without searching again.
DEFAULT_XGB_PARAMS = {
    "n_estimators": 184,
    "learning_rate": 0.0374,
    "max_depth": 5,
    "min_child_weight": 6.94,
    "subsample": 0.865,
    "colsample_bytree": 0.811,
    "reg_lambda": 0.394,
    "reg_alpha": 2.31,
}
DEFAULT_LOGREG_C = 0.0042  # strong L2 regularisation won the search

# Default operating point: flag the riskiest 20% of discharges for a
# transitional-care follow-up call. Chosen on the calibration split.
DEFAULT_ALERT_RATE = 0.20
