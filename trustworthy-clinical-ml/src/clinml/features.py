"""Feature engineering for the readmission cohort.

Two layers:
1. `engineer_features` builds clinically meaningful columns (ICD-9 groups,
   medication counts, grouped admission and discharge codes). These steps are
   row-wise and use no labels, so running them before the split is safe.
2. `make_preprocessor` builds the sklearn ColumnTransformer for imputation,
   scaling, and one-hot encoding. Anything learned from data (medians,
   category frequencies) lives here, inside the model Pipeline, so it is fit
   on training folds only. Fitting it on all data first is preprocessing
   leakage.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

MEDICATION_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]  # fmt: skip

# --------------------------------------------------------------------------- #
# Code groupings
# --------------------------------------------------------------------------- #

# ICD-9-CM chapters, with diabetes (250.xx) split out and the organ-specific
# symptom codes 785-788 folded into their organ system, following
# Strack et al. (2014).
_ICD9_RANGES = [
    (1, 139, "Infectious"),
    (140, 239, "Neoplasms"),
    (240, 279, "Endocrine/metabolic"),
    (280, 289, "Blood"),
    (290, 319, "Mental health"),
    (320, 389, "Nervous system"),
    (390, 459, "Circulatory"),
    (460, 519, "Respiratory"),
    (520, 579, "Digestive"),
    (580, 629, "Genitourinary"),
    (630, 679, "Pregnancy"),
    (680, 709, "Skin"),
    (710, 739, "Musculoskeletal"),
    (740, 759, "Congenital"),
    (760, 779, "Perinatal"),
    (780, 799, "Symptoms/ill-defined"),
    (800, 999, "Injury/poisoning"),
]
_SYMPTOM_OVERRIDES = {785: "Circulatory", 786: "Respiratory", 787: "Digestive", 788: "Genitourinary"}


def icd9_category(code) -> str:
    """Map a raw ICD-9 code string (e.g. '250.83', '428', 'V27') to a group."""
    if code is None or (isinstance(code, float) and np.isnan(code)) or code is pd.NA:
        return "Missing"
    code = str(code).strip()
    if not code or code.lower() == "nan":
        return "Missing"
    if code[0] in "Vv":
        return "Supplementary (V)"
    if code[0] in "Ee":
        return "External cause (E)"
    try:
        value = float(code)
    except ValueError:
        return "Other"
    major = int(value)
    if major == 250:
        return "Diabetes"
    if major in _SYMPTOM_OVERRIDES:
        return _SYMPTOM_OVERRIDES[major]
    for lo, hi, name in _ICD9_RANGES:
        if lo <= major <= hi:
            return name
    return "Other"


def _group_discharge(i: int) -> str:
    if i == 1:
        return "Home"
    if i in (6, 8):
        return "Home with services"
    if i in (3, 4, 24):
        return "Nursing facility"
    if i in (2, 5, 9, 10, 15, 22, 23, 27, 28, 29, 30):
        return "Other inpatient facility"
    if i == 7:
        return "Left against medical advice"
    return "Other/unknown"


def _group_admission_source(i: int) -> str:
    if i == 7:
        return "Emergency room"
    if i in (1, 2, 3):
        return "Referral"
    if i in (4, 5, 6, 10, 18, 22, 25, 26):
        return "Transfer"
    return "Other/unknown"


def _group_admission_type(i: int) -> str:
    return {1: "Emergency", 2: "Urgent", 3: "Elective", 7: "Emergency"}.get(i, "Other/unknown")


def _group_insurance(code) -> str:
    if pd.isna(code):
        return "Unknown"
    return {"MC": "Medicare", "MD": "Medicaid", "SP": "Self-pay"}.get(code, "Commercial/other")


def _age_midpoint(bracket: str) -> float:
    m = re.match(r"\[(\d+)-(\d+)\)", str(bracket))
    return (int(m.group(1)) + int(m.group(2))) / 2 if m else np.nan


def age_group_from_years(age: pd.Series) -> pd.Series:
    bins = [-np.inf, 50, 70, 80, np.inf]
    labels = ["<50", "50-69", "70-79", "80+"]
    return pd.cut(age, bins=bins, labels=labels, right=False).astype(str)


# --------------------------------------------------------------------------- #
# Row-wise feature engineering (label-free, safe before splitting)
# --------------------------------------------------------------------------- #


def engineer_features(cohort: pd.DataFrame, id_mappings: dict | None = None) -> pd.DataFrame:
    """Add model-ready columns to the cohort table. Original columns are kept."""
    df = cohort.copy()

    df["age_years"] = df["age"].map(_age_midpoint).astype(float)
    df["age_group"] = age_group_from_years(df["age_years"])
    df["race"] = df["race"].fillna("Unknown")
    df["insurance"] = df["payer_code"].map(_group_insurance)

    df["admission_type"] = df["admission_type_id"].map(_group_admission_type)
    df["admission_source"] = df["admission_source_id"].map(_group_admission_source)
    df["discharge_disposition"] = df["discharge_disposition_id"].map(_group_discharge)
    df["medical_specialty"] = df["medical_specialty"].fillna("Missing")

    for i in (1, 2, 3):
        df[f"diag_{i}_cat"] = df[f"diag_{i}"].map(icd9_category)

    for col in ("max_glu_serum", "A1Cresult"):
        df[col] = df[col].fillna("Not measured").replace({"None": "Not measured"})

    meds = df[[c for c in MEDICATION_COLUMNS if c in df.columns]]
    df["n_meds_changed"] = meds.isin(["Up", "Down"]).sum(axis=1)
    df["n_meds_active"] = (meds != "No").sum(axis=1)
    df["n_visits_prior_year"] = df[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1)

    df["med_change"] = df["change"].map({"Ch": "Yes", "No": "No"})
    df["diabetes_med"] = df["diabetesMed"]

    if id_mappings:  # keep readable descriptions for the EDA notebook
        df["discharge_description"] = df["discharge_disposition_id"].map(
            id_mappings.get("discharge_disposition_id", {})
        )
    return df


# --------------------------------------------------------------------------- #
# Learned preprocessing (must live inside the model pipeline)
# --------------------------------------------------------------------------- #


def make_preprocessor(
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
    scale: bool = True,
    min_frequency: int = 50,
) -> ColumnTransformer:
    """Impute, (optionally) scale numerics, and one-hot encode categoricals.

    Categories seen fewer than `min_frequency` times in *training* data are
    pooled into an "infrequent" bucket, which keeps rare specialties and ICD
    groups from producing tiny, noisy columns.
    """
    if numeric is None or categorical is None:
        default_num, default_cat = config.get_feature_lists()
        numeric = default_num if numeric is None else numeric
        categorical = default_cat if categorical is None else categorical

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [("num", Pipeline(num_steps), list(numeric)), ("cat", cat_pipe, list(categorical))],
        verbose_feature_names_out=True,
    )


def feature_source_map(feature_names, numeric: list[str], categorical: list[str]) -> dict[str, str]:
    """Map each transformed column (e.g. 'cat__insulin_Up') to its source column."""
    mapping = {}
    cats_by_len = sorted(categorical, key=len, reverse=True)
    for name in feature_names:
        prefix, _, rest = name.partition("__")
        if prefix == "num":
            mapping[name] = rest
            continue
        source = next((c for c in cats_by_len if rest.startswith(f"{c}_")), rest)
        mapping[name] = source
    return mapping


def pretty_feature_name(name: str, source: str | None = None) -> str:
    """'cat__insulin_Up' -> 'Insulin = Up'; 'num__age_years' -> 'Age (years)'."""
    prefix, _, rest = name.partition("__")
    if prefix == "num":
        return config.FEATURE_LABELS.get(rest, rest)
    source = source or rest
    level = rest[len(source) + 1 :] if rest.startswith(f"{source}_") else rest
    if level == "infrequent_sklearn":
        level = "(rare)"
    return f"{config.FEATURE_LABELS.get(source, source)} = {level}"
