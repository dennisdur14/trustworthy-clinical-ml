"""End-to-end pipeline that builds every artifact the dashboard and README use.

    python -m clinml.train                 # default hyperparameters (~3 min)
    python -m clinml.train --tune          # + randomised search with patient-grouped CV
    python -m clinml.train --fast          # skip the slow experiments (leakage, stability)

Outputs (artifacts/):
    models/{logreg,xgboost,los_xgboost,unfamiliarity}.joblib
    eval_data.parquet      calibration + test patients: features, risks, LOS predictions, unfamiliarity
    metrics.json           test metrics with bootstrap CIs, thresholds, cohort flow, checks, versions
    tables/*.csv           temporal validation, leakage, LOS, explanation stability, drug clock, tuning
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config, data, dimred, explain, leakage, los
from . import evaluation as ev
from . import models as zoo

MODEL_KEYS = ("logreg", "xgboost")


@dataclass
class Artifacts:
    models: dict
    eval_data: pd.DataFrame
    metrics: dict
    tables: dict = field(default_factory=dict)
    los_model: object = None
    detector: object = None

    def split(self, name: str) -> pd.DataFrame:
        return self.eval_data[self.eval_data["split"] == name].reset_index(drop=True)

    @property
    def calib(self) -> pd.DataFrame:
        return self.split("calib")

    @property
    def test(self) -> pd.DataFrame:
        return self.split("test")

    @property
    def leakage(self) -> pd.DataFrame | None:
        return self.tables.get("leakage")


def _versions() -> dict:
    import mapie
    import shap
    import sklearn
    import xgboost

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "shap": shap.__version__,
        "mapie": mapie.__version__,
    }


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def temporal_validation(df: pd.DataFrame, xgb_params: dict, logreg_c: float) -> tuple[dict, pd.DataFrame]:
    """Fit on the past, test on the future; plus performance by later time period."""
    ts = data.temporal_split(df)
    results = {}
    for name, params in (("logreg", {"C": logreg_c}), ("xgboost", xgb_params)):
        pipe = zoo.fit_model(name, ts.train, params=params)
        p = zoo.predict_risk(pipe, ts.test)
        m = ev.classification_metrics(ts.test[config.TARGET], p)
        results[name] = {k: m[k] for k in ("auroc", "auprc", "brier", "o_e_ratio", "calibration_slope", "prevalence", "mean_predicted")}

    # A model frozen after the first 40% of encounters, scored on each later period.
    ordered = df.sort_values(config.ID_COL).reset_index(drop=True)
    cut = int(0.4 * len(ordered))
    frozen = zoo.fit_model("xgboost", ordered.iloc[:cut], params=xgb_params)
    later = ordered.iloc[cut:].copy()
    later["period"] = pd.qcut(np.arange(len(later)), 6, labels=False) + 1
    later["risk"] = zoo.predict_risk(frozen, later)
    rows = []
    for period, g in later.groupby("period"):
        rows.append({
            "period": int(period),
            "label": f"Period {int(period)}",
            "n": len(g),
            "auroc": ev.auroc(g[config.TARGET], g["risk"]),
            "o_e_ratio": ev.observed_expected(g[config.TARGET], g["risk"]),
            "prevalence": float(g[config.TARGET].mean()),
            "mean_risk": float(g["risk"].mean()),
            "rosiglitazone_use": float((g["rosiglitazone"] != "No").mean()),
        })  # fmt: skip
    return results, pd.DataFrame(rows)


def build_artifacts(
    out_dir: Path | str | None = None,
    tune: bool = False,
    n_iter: int = 25,
    fast: bool = False,
    n_boot: int = 500,
    verbose: bool = True,
) -> Artifacts:
    out_dir = Path(out_dir) if out_dir is not None else config.ARTIFACTS_DIR
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    tables: dict[str, pd.DataFrame] = {}

    log("[1/8] Loading cohort and splitting by patient ...")
    df, flow = data.load_cohort(return_flow=True)
    splits = data.patient_split(df)
    log(splits.summary().to_string(index=False))

    xgb_params = dict(config.DEFAULT_XGB_PARAMS)
    logreg_c = config.DEFAULT_LOGREG_C
    if tune:
        log(f"[2/8] Tuning: randomised search, {n_iter} candidates, patient-grouped 5-fold CV ...")
        s_lr = zoo.tune("logreg", splits.train, n_iter=max(8, n_iter // 3))
        s_xgb = zoo.tune("xgboost", splits.train, n_iter=n_iter)
        tables["tuning_logreg"] = zoo.search_results(s_lr)
        tables["tuning_xgboost"] = zoo.search_results(s_xgb)
        logreg_c = float(s_lr.best_params_["model__C"])
        xgb_params = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in s_xgb.best_params_.items()}
        log(f"      best logreg C={logreg_c:.4g}; best xgboost {xgb_params}")
    else:
        log("[2/8] Using default hyperparameters from clinml.config (run with --tune to search)")

    log("[3/8] Fitting risk models, length-of-stay model, and unfamiliarity detector ...")
    fitted = {
        "logreg": zoo.fit_model("logreg", splits.train, params={"C": logreg_c}),
        "xgboost": zoo.fit_model("xgboost", splits.train, params=xgb_params),
    }
    lnum, lcat = los.feature_lists(False)
    los_model = los.make_regressor("xgboost").fit(splits.train[lnum + lcat], splits.train[los.TARGET])
    detector = dimred.UnfamiliarityDetector().fit(splits.train, splits.calib)
    for name, obj in {**fitted, "los_xgboost": los_model, "unfamiliarity": detector}.items():
        joblib.dump(obj, out_dir / "models" / f"{name}.joblib")

    log("[4/8] Scoring calibration and test patients ...")
    num, cat = config.get_feature_lists(include_sensitive=True)
    keep = list(dict.fromkeys([config.ID_COL, config.GROUP_COL, config.TARGET, *config.SENSITIVE_ATTRIBUTES, *num, *cat,
                               "time_in_hospital", "rosiglitazone"]))  # fmt: skip
    frames = []
    for split_name in ("calib", "test"):
        part = getattr(splits, split_name)[keep].copy()
        part.insert(0, "split", split_name)
        for name, pipe in fitted.items():
            part[f"risk_{name}"] = zoo.predict_risk(pipe, part)
        part["los_pred"] = los_model.predict(part[lnum + lcat])
        unf = detector.score(part)
        part["unfamiliarity"], part["unfamiliar"] = unf["unfamiliarity"].to_numpy(), unf["unfamiliar"].to_numpy()
        frames.append(part)
    eval_data = pd.concat(frames, ignore_index=True)
    eval_data.to_parquet(out_dir / "eval_data.parquet", index=False)

    calib, test = frames
    y_test = test[config.TARGET].to_numpy()
    model_metrics = {}
    for name in fitted:
        thr = ev.threshold_for_alert_rate(calib[f"risk_{name}"], config.DEFAULT_ALERT_RATE)
        point = ev.classification_metrics(y_test, test[f"risk_{name}"], threshold=thr)
        ci = ev.bootstrap_metrics(y_test, test[f"risk_{name}"].to_numpy(), clusters=test[config.GROUP_COL], n_boot=n_boot).set_index("metric")
        point["ci"] = {m: [ci.loc[m, "ci_low"], ci.loc[m, "ci_high"]] for m in ci.index}
        model_metrics[name] = point
        log(f"      {zoo.MODEL_NAMES[name]:<20} AUROC {point['auroc']:.3f} [{ci.loc['auroc', 'ci_low']:.3f}-{ci.loc['auroc', 'ci_high']:.3f}]"
            f"  AUPRC {point['auprc']:.3f}  Brier {point['brier']:.4f}  O/E {point['o_e_ratio']:.2f}")  # fmt: skip
    paired = ev.paired_auroc_difference(y_test, test["risk_xgboost"].to_numpy(), test["risk_logreg"].to_numpy(),
                                        clusters=test[config.GROUP_COL], n_boot=n_boot)  # fmt: skip
    los_test = los.regression_metrics(test[los.TARGET], test["los_pred"])

    log("[5/8] Temporal validation (train on earlier encounters, test on later ones) ...")
    temporal, temporal_curve = temporal_validation(df, xgb_params, logreg_c)
    tables["temporal_curve"] = temporal_curve
    raw = data.load_raw()
    tables["drug_clock"] = data.chronology_evidence(raw)
    tables["drug_usage"] = data.usage_by_time(raw)
    log(f"      XGBoost AUROC: random split {model_metrics['xgboost']['auroc']:.3f} vs temporal {temporal['xgboost']['auroc']:.3f}")

    log("[6/8] Length-of-stay regression (admission-time vs leaky in-stay features) ...")
    tables["los_models"] = los.compare_models(splits.train, splits.test)

    if fast:
        log("[7/8] --fast: skipping explanation stability")
        log("[8/8] --fast: skipping leakage experiments")
    else:
        log("[7/8] Explanation stability (5 patient-level bootstrap refits) ...")
        tables["stability"] = explain.importance_stability(splits.train, splits.calib.sample(1000, random_state=0), n_resamples=5)
        log("[8/8] Leakage experiments (same model, leaky vs. correct pipeline) ...")
        tables["leakage"] = leakage.run_all(df, verbose=verbose)
        log(tables["leakage"][["experiment", "setup", "auroc", "auroc_inflation"]].round(3).to_string(index=False))

    for name, table in tables.items():
        table.to_csv(out_dir / "tables" / f"{name}.csv", index=False)

    metrics = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "Diabetes 130-US Hospitals 1999-2008 (UCI #296)",
        "target": "30-day readmission (readmitted == '<30')",
        "intended_use": (
            "Rank adult inpatients with diabetes at discharge by risk of 30-day readmission so that a "
            "transitional-care team can prioritise follow-up calls. Decision support only: not for "
            "denying or rationing care."
        ),
        "default_alert_rate": config.DEFAULT_ALERT_RATE,
        "cohort_flow": flow.to_dict(orient="records"),
        "splits": splits.summary().to_dict(orient="records"),
        "hyperparameters": {"logreg": {"C": logreg_c}, "xgboost": xgb_params},
        "tuned": tune,
        "checks": {
            "patient_overlap_train_test": data.patient_overlap(splits.train, splits.test),
            "patient_overlap_train_calib": data.patient_overlap(splits.train, splits.calib),
            "patient_overlap_calib_test": data.patient_overlap(splits.calib, splits.test),
        },
        "models": model_metrics,
        "paired_auroc_xgb_minus_logreg": paired,
        "temporal": temporal,
        "los": {"test": los_test, "features": lnum + lcat},
        "unfamiliarity": {
            "pca_components": detector.n_components,
            "flag_rate_test": float(test["unfamiliar"].mean()),
            "flag_quantile": detector.flag_quantile,
        },
        "versions": _versions(),
        "build_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2))
    log(f"Done in {time.time() - t0:.0f}s -> {out_dir}")
    return Artifacts(models=fitted, eval_data=eval_data, metrics=metrics, tables=tables, los_model=los_model, detector=detector)


def artifacts_exist(out_dir: Path | str | None = None) -> bool:
    out_dir = Path(out_dir) if out_dir is not None else config.ARTIFACTS_DIR
    needed = [out_dir / "metrics.json", out_dir / "eval_data.parquet"] + [
        out_dir / "models" / f"{m}.joblib" for m in (*MODEL_KEYS, "los_xgboost", "unfamiliarity")
    ]
    return all(p.exists() for p in needed)


def load_artifacts(out_dir: Path | str | None = None) -> Artifacts:
    out_dir = Path(out_dir) if out_dir is not None else config.ARTIFACTS_DIR
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = {m: joblib.load(out_dir / "models" / f"{m}.joblib") for m in MODEL_KEYS}
        los_model = joblib.load(out_dir / "models" / "los_xgboost.joblib")
        detector = joblib.load(out_dir / "models" / "unfamiliarity.joblib")
    tables = {p.stem: pd.read_csv(p) for p in sorted((out_dir / "tables").glob("*.csv"))}
    return Artifacts(
        models=fitted,
        eval_data=pd.read_parquet(out_dir / "eval_data.parquet"),
        metrics=json.loads((out_dir / "metrics.json").read_text()),
        tables=tables,
        los_model=los_model,
        detector=detector,
    )


def load_or_build(out_dir: Path | str | None = None, **kwargs) -> Artifacts:
    """Load saved artifacts; rebuild if missing or saved with other library versions."""
    if artifacts_exist(out_dir):
        try:
            art = load_artifacts(out_dir)
            saved = {k: v for k, v in art.metrics.get("versions", {}).items() if k != "python"}
            if saved == {k: v for k, v in _versions().items() if k != "python"}:
                return art
        except Exception:  # noqa: BLE001 - any unpickling problem means "rebuild"
            pass
    return build_artifacts(out_dir, **kwargs)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true", help="run randomised hyperparameter search")
    parser.add_argument("--n-iter", type=int, default=25, help="search candidates for XGBoost")
    parser.add_argument("--fast", action="store_true", help="skip leakage and stability experiments")
    parser.add_argument("--n-boot", type=int, default=500, help="bootstrap resamples for CIs")
    parser.add_argument("--out", type=Path, default=None, help="artifact directory")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    build_artifacts(args.out, tune=args.tune, n_iter=args.n_iter, fast=args.fast, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
