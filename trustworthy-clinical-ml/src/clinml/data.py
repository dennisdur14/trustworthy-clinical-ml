"""Download, load, and clean the Diabetes 130-US Hospitals dataset.

The public data come from UCI as one CSV with one row per hospital *encounter*.
A patient can have many encounters (up to 40), so `patient_nbr`, not the row,
is the unit for splitting. Mixing one patient's encounters across train and
test is data leakage (see `clinml.leakage`).
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from . import config

# --------------------------------------------------------------------------- #
# Download & raw loading
# --------------------------------------------------------------------------- #


def download_data(dest: Path | str | None = None, force: bool = False) -> Path:
    """Download and unzip the UCI archive into `dest` (default: data/raw).

    Returns the path of `diabetic_data.csv`.
    """
    dest = Path(dest) if dest is not None else config.RAW_DIR
    dest.mkdir(parents=True, exist_ok=True)
    csv_path = dest / config.RAW_CSV
    if csv_path.exists() and not force:
        return csv_path

    print(f"Downloading dataset from UCI -> {dest} ...")
    with urllib.request.urlopen(config.UCI_URL, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in (config.RAW_CSV, config.ID_MAPPING_CSV):
            # The archive may nest files in a folder; match on the basename.
            name = next(n for n in zf.namelist() if n.endswith(member))
            (dest / member).write_bytes(zf.read(name))
    print("Done.")
    return csv_path


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw encounter table, downloading it on first use.

    Missing values are coded as "?" in the source file. "None" in
    `max_glu_serum` / `A1Cresult` means *not measured*, which is information,
    not missingness, so we keep it as a string.
    """
    path = Path(path) if path is not None else download_data()
    return pd.read_csv(path, na_values=["?", ""], keep_default_na=False, low_memory=False)


def load_id_mappings(path: Path | str | None = None) -> dict[str, dict[int, str]]:
    """Parse IDS_mapping.csv (three tables stacked in one file)."""
    path = Path(path) if path is not None else config.RAW_DIR / config.ID_MAPPING_CSV
    mappings: dict[str, dict[int, str]] = {}
    current: str | None = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line == ",":
            current = None
            continue
        key, _, desc = line.partition(",")
        if current is None:
            current = key
            mappings[current] = {}
            continue
        if key.isdigit():
            mappings[current][int(key)] = desc.strip().strip('"').strip()
    return mappings


# --------------------------------------------------------------------------- #
# Cohort definition
# --------------------------------------------------------------------------- #


@dataclass
class CohortFlow:
    """CONSORT-style record of how many encounters survive each exclusion."""

    steps: list[tuple[str, int, int]] = field(default_factory=list)

    def add(self, step: str, df: pd.DataFrame) -> None:
        self.steps.append((step, len(df), df[config.GROUP_COL].nunique()))

    def to_frame(self) -> pd.DataFrame:
        out = pd.DataFrame(self.steps, columns=["step", "encounters", "patients"])
        out["removed"] = (-out["encounters"].diff()).fillna(0).astype(int)
        return out


def build_cohort(raw: pd.DataFrame, return_flow: bool = False):
    """Apply inclusion/exclusion criteria and define the prediction target.

    Target: readmission within 30 days of discharge (`readmitted == "<30"`).
    Exclusions:
      1. Encounters ending in death or hospice (the outcome cannot occur).
      2. Records with invalid/unknown sex (3 rows).
    Rows are sorted by `encounter_id`, which is chronological within patient
    (prior-visit counts rise with it), so "prior" features can be computed.
    """
    flow = CohortFlow()
    df = raw.copy()
    flow.add("All encounters in source file", df)

    df = df.loc[~df["discharge_disposition_id"].isin(config.EXCLUDED_DISCHARGE_IDS)]
    flow.add("Exclude death / hospice discharges", df)

    df = df.loc[df["gender"].isin(["Female", "Male"])]
    flow.add("Exclude unknown/invalid sex", df)

    df = df.sort_values(config.ID_COL).reset_index(drop=True)
    df[config.TARGET] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])

    if return_flow:
        return df, flow.to_frame()
    return df


def load_cohort(cache: bool = True, return_flow: bool = False):
    """Raw data -> cohort -> engineered features, cached to data/processed."""
    from .features import engineer_features  # local import avoids a cycle

    cache_path = config.PROCESSED_DIR / "cohort.parquet"
    flow_path = config.PROCESSED_DIR / "cohort_flow.csv"
    if cache and cache_path.exists() and flow_path.exists():
        df = pd.read_parquet(cache_path)
        flow = pd.read_csv(flow_path)
    else:
        raw = load_raw()
        cohort, flow = build_cohort(raw, return_flow=True)
        df = engineer_features(cohort, id_mappings=_maybe_id_mappings())
        if cache:
            config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_path, index=False)
            flow.to_csv(flow_path, index=False)
    return (df, flow) if return_flow else df


def _maybe_id_mappings():
    path = config.RAW_DIR / config.ID_MAPPING_CSV
    return load_id_mappings(path) if path.exists() else None


# --------------------------------------------------------------------------- #
# Patient-level splitting
# --------------------------------------------------------------------------- #


@dataclass
class Splits:
    train: pd.DataFrame
    calib: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        rows = []
        for name in ("train", "calib", "test"):
            part = getattr(self, name)
            rows.append(
                {
                    "split": name,
                    "encounters": len(part),
                    "patients": part[config.GROUP_COL].nunique(),
                    "readmit_rate": part[config.TARGET].mean(),
                }
            )
        return pd.DataFrame(rows)


def patient_split(
    df: pd.DataFrame,
    calib_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = config.RANDOM_STATE,
) -> Splits:
    """Split into train / calibration / test with **no patient in two splits**.

    * train  - fit models, run cross-validation and tuning
    * calib  - choose thresholds, conformal calibration, drift reference
    * test   - touched once, for the final report
    """
    groups = df[config.GROUP_COL].to_numpy()
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    dev_idx, test_idx = next(outer.split(df, groups=groups))
    dev, test = df.iloc[dev_idx], df.iloc[test_idx]

    inner_size = calib_size / (1.0 - test_size)
    inner = GroupShuffleSplit(n_splits=1, test_size=inner_size, random_state=random_state + 1)
    tr_idx, cal_idx = next(inner.split(dev, groups=dev[config.GROUP_COL].to_numpy()))
    train, calib = dev.iloc[tr_idx], dev.iloc[cal_idx]

    _assert_disjoint(train, calib, test)
    return Splits(
        train=train.reset_index(drop=True),
        calib=calib.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def _assert_disjoint(*parts: pd.DataFrame) -> None:
    seen: set = set()
    for part in parts:
        ids = set(part[config.GROUP_COL].unique())
        overlap = seen & ids
        if overlap:
            raise AssertionError(f"{len(overlap)} patients appear in more than one split")
        seen |= ids


def patient_overlap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Fraction of rows in `b` whose patient also appears in `a`."""
    ids = set(a[config.GROUP_COL].unique())
    return float(np.mean(b[config.GROUP_COL].isin(ids)))


# --------------------------------------------------------------------------- #
# Time: the file has no dates, but encounter_id is chronological
# --------------------------------------------------------------------------- #

# Drug events that act as a clock (FDA dates). If encounter_id is chronological,
# a drug must not appear before its approval, and use should change after a warning.
DRUG_CLOCK = {
    "troglitazone": "Withdrawn from the US market, Mar 2000",
    "glyburide-metformin": "Approved Jul 2000",
    "glipizide-metformin": "Approved Oct 2002",
    "metformin-rosiglitazone": "Approved Oct 2002",
    "metformin-pioglitazone": "Approved Aug 2005",
    "glimepiride-pioglitazone": "Approved Jul 2006",
}


def chronology_evidence(raw: pd.DataFrame) -> pd.DataFrame:
    """Where (as a percentile of encounter_id) does each dated drug first and last appear?"""
    pct = raw[config.ID_COL].rank(pct=True)
    rows = []
    for drug, event in DRUG_CLOCK.items():
        used = raw[drug] != "No"
        rows.append(
            {
                "drug": drug,
                "fda_event": event,
                "encounters": int(used.sum()),
                "first_pct": float(pct[used].min()) if used.any() else np.nan,
                "median_pct": float(pct[used].median()) if used.any() else np.nan,
                "last_pct": float(pct[used].max()) if used.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def usage_by_time(raw: pd.DataFrame, columns=("rosiglitazone", "pioglitazone"), n_bins: int = 10) -> pd.DataFrame:
    """Share of encounters using each drug per encounter_id decile (rosiglitazone falls
    sharply after the FDA's May 2007 cardiovascular safety warning)."""
    bins = pd.qcut(raw[config.ID_COL].rank(method="first"), n_bins, labels=False)
    out = pd.DataFrame({"time_bin": bins})
    for c in columns:
        out[c] = (raw[c] != "No").astype(float)
    return out.groupby("time_bin").mean().reset_index()


def temporal_split(df: pd.DataFrame, train_frac: float = 0.6, calib_frac: float = 0.2) -> Splits:
    """Earliest encounters -> train, next -> calibration, latest -> test.

    This mimics deployment: fit on the past, use on the future. Patients may
    appear in several periods, as returning patients do in practice. Caveat:
    without dates we cannot leave the 30-day gap a real pipeline would need for
    the last training labels to mature.
    """
    ordered = df.sort_values(config.ID_COL).reset_index(drop=True)
    a = int(len(ordered) * train_frac)
    b = int(len(ordered) * (train_frac + calib_frac))
    return Splits(train=ordered.iloc[:a].reset_index(drop=True), calib=ordered.iloc[a:b].reset_index(drop=True),
                  test=ordered.iloc[b:].reset_index(drop=True))  # fmt: skip
