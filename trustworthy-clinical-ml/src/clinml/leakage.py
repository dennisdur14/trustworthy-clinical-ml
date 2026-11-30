"""Data-leakage experiments: the same model, scored honestly and dishonestly.

Leakage means information that would not be available at prediction time (or
that comes from the evaluation data itself) reaches the model during training
or evaluation. The result is a model that looks better in the notebook than
it will ever perform at the bedside.

Three common forms, each reproduced on the readmission data:

1. Patient overlap: random *row* splits put encounters of the same patient
   in both train and test, so the model is graded partly on patients it has
   already seen.
2. Future information: a feature computed over the whole dataset (e.g. "how
   many encounters does this patient have?") includes encounters that happen
   *after* the discharge we are predicting for. A readmission is itself such
   an encounter, so the label leaks into the feature.
3. Preprocessing leakage: target-encoding high-cardinality diagnosis codes
   with outcome rates computed on *all* rows, test labels included. Every
   learned transformation must be fit inside the training folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from . import config
from . import evaluation as ev
from .models import make_pipeline


def _fit_score(train, test, numeric, categorical, model: str = "xgboost", params=None) -> dict:
    pipe = make_pipeline(model, params=params, numeric=numeric, categorical=categorical)
    cols = numeric + categorical
    pipe.fit(train[cols], train[config.TARGET])
    p = pipe.predict_proba(test[cols])[:, 1]
    y = test[config.TARGET].to_numpy()
    return {"auroc": ev.auroc(y, p), "auprc": ev.auprc(y, p)}


def _grouped_split(df, test_size=0.25, random_state=config.RANDOM_STATE):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    tr, te = next(gss.split(df, groups=df[config.GROUP_COL]))
    return df.iloc[tr], df.iloc[te]


def add_encounter_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Add a legitimate and a leaky version of 'number of encounters'.

    * n_encounters_prior: encounters of this patient *before* this one
      (computable at discharge time).
    * n_encounters_total: encounters of this patient in the *whole* dataset,
      which counts future encounters, including the readmission itself.
    """
    out = df.sort_values(config.ID_COL).copy()
    g = out.groupby(config.GROUP_COL)[config.ID_COL]
    out["n_encounters_prior"] = g.cumcount()
    out["n_encounters_total"] = g.transform("count")
    return out.loc[df.index]


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #


def patient_overlap_experiment(
    df: pd.DataFrame,
    model: str = "random_forest",
    params: dict | None = None,
    test_size: float = 0.25,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Random row split vs patient-grouped split, same model and features.

    The memorisation effect is largest for flexible models (deep trees), which
    is why the default here is a random forest with fully grown trees.
    """
    num, cat = config.get_feature_lists()
    num = num + ["n_encounters_prior"]
    data = add_encounter_counts(df)
    params = params if params is not None else {"min_samples_leaf": 1, "n_estimators": 300}

    tr, te = train_test_split(data, test_size=test_size, stratify=data[config.TARGET], random_state=random_state)
    leaky = _fit_score(tr, te, num, cat, model, params)
    leaky["patient_overlap"] = float(te[config.GROUP_COL].isin(set(tr[config.GROUP_COL])).mean())

    tr, te = _grouped_split(data, test_size, random_state)
    honest = _fit_score(tr, te, num, cat, model, params)
    honest["patient_overlap"] = float(te[config.GROUP_COL].isin(set(tr[config.GROUP_COL])).mean())

    return pd.DataFrame(
        [
            {"experiment": "Patient overlap", "setup": "Leaky: random row split", "leaky": True, **leaky},
            {"experiment": "Patient overlap", "setup": "Correct: split by patient", "leaky": False, **honest},
        ]
    )


def future_information_experiment(
    df: pd.DataFrame,
    model: str = "xgboost",
    test_size: float = 0.25,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Prior-encounter count (legitimate) vs total-encounter count (leaks the future)."""
    num, cat = config.get_feature_lists()
    data = add_encounter_counts(df)
    tr, te = _grouped_split(data, test_size, random_state)
    honest = _fit_score(tr, te, num + ["n_encounters_prior"], cat, model)
    leaky = _fit_score(tr, te, num + ["n_encounters_total"], cat, model)
    return pd.DataFrame(
        [
            {"experiment": "Future information", "setup": "Leaky: count of ALL encounters", "leaky": True, **leaky},
            {"experiment": "Future information", "setup": "Correct: count of PRIOR encounters", "leaky": False, **honest},
        ]
    )


def target_encoding_experiment(
    df: pd.DataFrame,
    model: str = "xgboost",
    test_size: float = 0.25,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Target-encode raw ICD-9 codes (~700 levels each) before vs. after splitting."""
    from sklearn.preprocessing import TargetEncoder

    num, cat = config.get_feature_lists()
    code_cols = ["diag_1", "diag_2", "diag_3"]
    data = df.copy()
    for c in code_cols:
        data[c] = data[c].fillna("Missing").astype(str)
    tr, te = _grouped_split(data, test_size, random_state)

    # Leaky: outcome rate per code computed on ALL rows (test labels included).
    leaky_tr, leaky_te = tr.copy(), te.copy()
    te_cols = []
    for c in code_cols:
        rate = data.groupby(c)[config.TARGET].mean()
        leaky_tr[f"{c}_te"] = tr[c].map(rate).to_numpy()
        leaky_te[f"{c}_te"] = te[c].map(rate).to_numpy()
        te_cols.append(f"{c}_te")
    leaky = _fit_score(leaky_tr, leaky_te, num + te_cols, cat, model)

    # Correct: encoder fit on training rows only, with internal cross-fitting so
    # a training row's own label never feeds its own encoding.
    enc = TargetEncoder(target_type="binary", random_state=random_state)
    ok_tr, ok_te = tr.copy(), te.copy()
    ok_tr[te_cols] = enc.fit_transform(tr[code_cols], tr[config.TARGET])
    ok_te[te_cols] = enc.transform(te[code_cols])
    honest = _fit_score(ok_tr, ok_te, num + te_cols, cat, model)

    return pd.DataFrame(
        [
            {"experiment": "Preprocessing leakage", "setup": "Leaky: target-encode before split", "leaky": True, **leaky},
            {"experiment": "Preprocessing leakage", "setup": "Correct: encode inside training fold", "leaky": False, **honest},
        ]
    )


def run_all(df: pd.DataFrame, random_state: int = config.RANDOM_STATE, verbose: bool = True) -> pd.DataFrame:
    frames = []
    for fn in (patient_overlap_experiment, future_information_experiment, target_encoding_experiment):
        if verbose:
            print(f"  running {fn.__name__} ...", flush=True)
        frames.append(fn(df, random_state=random_state))
    out = pd.concat(frames, ignore_index=True)
    honest = out[~out["leaky"]].set_index("experiment")["auroc"]
    out["auroc_inflation"] = out["auroc"] - out["experiment"].map(honest)
    return out


LEAKAGE_EXPLANATIONS = {
    "Patient overlap": (
        "About 1 in 4 patients has more than one stay (46% of all encounters). A random row split puts "
        "40% of test encounters in the hands of patients the model has already seen. On this dataset that "
        "barely changes AUROC (+0.001): outcomes vary across a patient's stays and the features don't "
        "identify patients well enough to memorise them. Split by patient anyway. Correlated encounters "
        "make confidence intervals too narrow, the estimate silently mixes returning and new patients, "
        "and with images, notes or IDs the same mistake can inflate results enormously. Fix: "
        "GroupShuffleSplit / StratifiedGroupKFold on patient_nbr."
    ),
    "Future information": (
        "'Number of encounters in the dataset' looks innocent, but it counts encounters *after* the "
        "discharge being scored, and a readmission is one of them. Fix: compute every feature from "
        "data timestamped before the prediction time (here: encounters with a smaller encounter_id)."
    ),
    "Preprocessing leakage": (
        "Encoding each ICD-9 code by its readmission rate on the full dataset uses the test labels. "
        "Rare codes are the worst: a code seen once encodes that patient's outcome exactly. Fix: fit "
        "every learned transformation (encoders, scalers, imputers, feature selection) inside the "
        "training fold, ideally as a step in an sklearn Pipeline."
    ),
}
