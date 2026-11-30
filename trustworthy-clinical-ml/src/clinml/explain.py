"""Model explanations: SHAP values and logistic-regression coefficients.

Explanations describe the *model*, not the biology. A feature with a large SHAP
value is one the model relies on; it is not necessarily a cause of readmission.
That reliance can still reveal problems: a proxy for access to care, a
documentation artifact, or leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import feature_source_map, pretty_feature_name


@dataclass
class ShapResult:
    """SHAP values (log-odds scale) for one model on a set of patients."""

    values: np.ndarray  # (n_samples, n_transformed_features)
    base_value: float
    columns: list[str]  # transformed column names, e.g. 'cat__insulin_Up'
    labels: list[str]  # pretty names, e.g. 'Insulin = Up'
    sources: list[str]  # source feature per column, e.g. 'insulin'
    X_transformed: np.ndarray
    X_raw: pd.DataFrame

    @property
    def explanation(self) -> shap.Explanation:
        """For SHAP's own plots: shap.plots.beeswarm(result.explanation)."""
        return shap.Explanation(
            values=self.values,
            base_values=np.full(len(self.values), self.base_value),
            data=self.X_transformed,
            feature_names=self.labels,
        )

    def by_source(self) -> pd.DataFrame:
        """Sum one-hot SHAP columns back to their original feature (additive)."""
        frame = pd.DataFrame(self.values, columns=self.columns)
        return frame.T.groupby(np.asarray(self.sources)).sum().T

    def source_explanation(self) -> shap.Explanation:
        """Explanation on original features; categorical data shown as codes."""
        agg = self.by_source()
        data = self.X_raw[agg.columns].copy()
        for c in data.columns:
            if not pd.api.types.is_numeric_dtype(data[c]):
                data[c] = pd.factorize(data[c])[0]
        return shap.Explanation(
            values=agg.to_numpy(),
            base_values=np.full(len(agg), self.base_value),
            data=data.to_numpy(dtype=float),
            feature_names=list(agg.columns),
        )


def compute_shap(
    pipeline: Pipeline,
    X: pd.DataFrame,
    background: pd.DataFrame | None = None,
    max_background: int = 500,
    random_state: int = 0,
) -> ShapResult:
    """TreeExplainer for tree ensembles, LinearExplainer for logistic regression."""
    pre = pipeline.named_steps["preprocess"]
    est = pipeline.named_steps["model"]
    cols = list(pre.feature_names_in_)
    X = X[cols]
    Xt = np.asarray(pre.transform(X), dtype=float)
    names = list(pre.get_feature_names_out())
    numeric = list(pre.transformers_[0][2])
    categorical = list(pre.transformers_[1][2])
    smap = feature_source_map(names, numeric, categorical)

    if isinstance(est, LogisticRegression):
        bg = X if background is None else background[cols]
        bg = bg.sample(min(max_background, len(bg)), random_state=random_state)
        bg_t = np.asarray(pre.transform(bg), dtype=float)
        explainer = shap.LinearExplainer(est, shap.maskers.Independent(bg_t, max_samples=len(bg_t)))
        values = explainer.shap_values(Xt)
        base = float(np.ravel(explainer.expected_value)[0])
    else:
        explainer = shap.TreeExplainer(est)
        values = explainer.shap_values(Xt)
        base = explainer.expected_value
        if isinstance(values, list):  # older SHAP returns one array per class
            values, base = values[1], np.ravel(base)[1]
        elif values.ndim == 3:  # (n, features, classes)
            values, base = values[:, :, 1], np.ravel(base)[1]
        base = float(np.ravel(base)[-1])

    return ShapResult(
        values=np.asarray(values, dtype=float),
        base_value=base,
        columns=names,
        labels=[pretty_feature_name(n, smap[n]) for n in names],
        sources=[smap[n] for n in names],
        X_transformed=Xt,
        X_raw=X.reset_index(drop=True),
    )


def global_importance(result: ShapResult, by_source: bool = True) -> pd.DataFrame:
    """Mean |SHAP| per feature, sorted (also signed mean for direction)."""
    if by_source:
        agg = result.by_source()
        imp = pd.DataFrame({"feature": agg.columns, "mean_abs_shap": agg.abs().mean().to_numpy()})
    else:
        imp = pd.DataFrame(
            {
                "feature": result.labels,
                "source": result.sources,
                "mean_abs_shap": np.abs(result.values).mean(axis=0),
                "mean_shap": result.values.mean(axis=0),
            }
        )
    return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def local_explanation(result: ShapResult, i: int, top_k: int = 10) -> pd.DataFrame:
    """Why did the model score patient `i` this way? (source-level contributions)"""
    agg = result.by_source().iloc[i]
    raw = result.X_raw.iloc[i]
    df = pd.DataFrame({"feature": agg.index, "shap": agg.to_numpy()})
    df["value"] = [_fmt(raw[f]) if f in raw.index else "" for f in df["feature"]]
    df = df.reindex(df["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    if len(df) > top_k:
        rest = df.iloc[top_k:]
        df = pd.concat(
            [df.iloc[:top_k], pd.DataFrame([{"feature": f"{len(rest)} other features", "shap": rest["shap"].sum(), "value": ""}])],
            ignore_index=True,
        )
    return df


def predicted_log_odds(result: ShapResult, i: int) -> float:
    return float(result.base_value + result.values[i].sum())


def beeswarm_frame(result: ShapResult, top_k: int = 12, max_points: int = 1500, random_state: int = 0) -> pd.DataFrame:
    """Long table for a custom beeswarm: SHAP value + within-feature value percentile."""
    agg = result.by_source()
    order = agg.abs().mean().sort_values(ascending=False).index[:top_k]
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(agg), size=min(max_points, len(agg)), replace=False)
    frames = []
    for f in order:
        raw = result.X_raw[f].iloc[idx]
        if pd.api.types.is_numeric_dtype(raw):
            pct = raw.rank(pct=True).to_numpy()
        else:
            pct = np.full(len(raw), np.nan)
        frames.append(
            pd.DataFrame(
                {"feature": f, "shap": agg[f].iloc[idx].to_numpy(), "value_pct": pct, "value": raw.astype(str).to_numpy()}
            )
        )
    return pd.concat(frames, ignore_index=True)


def logreg_coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """Coefficients of a fitted logistic-regression pipeline as odds ratios.

    Numeric inputs are standardised, so a numeric odds ratio is per 1 SD.
    One-hot coefficients compare against the overall regularised baseline.
    """
    pre = pipeline.named_steps["preprocess"]
    est = pipeline.named_steps["model"]
    names = list(pre.get_feature_names_out())
    smap = feature_source_map(names, list(pre.transformers_[0][2]), list(pre.transformers_[1][2]))
    coef = np.ravel(est.coef_)
    out = pd.DataFrame(
        {
            "feature": [pretty_feature_name(n, smap[n]) for n in names],
            "source": [smap[n] for n in names],
            "coef": coef,
            "odds_ratio": np.exp(coef),
        }
    )
    return out.reindex(out["coef"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def importance_agreement(imp_a: pd.DataFrame, imp_b: pd.DataFrame) -> float:
    """Spearman rank correlation between two source-level importance tables."""
    merged = imp_a.merge(imp_b, on="feature", suffixes=("_a", "_b"))
    return float(spearmanr(merged["mean_abs_shap_a"], merged["mean_abs_shap_b"]).statistic)


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:g}"
    return str(v)


# --------------------------------------------------------------------------- #
# Explanation stability
# --------------------------------------------------------------------------- #


def importance_stability(
    train: pd.DataFrame,
    explain_on: pd.DataFrame,
    model_name: str = "xgboost",
    n_resamples: int = 5,
    random_state: int = 0,
) -> pd.DataFrame:
    """Refit the model on patient-level bootstrap resamples; recompute global SHAP.

    If the top features reshuffle when the training data barely change,
    the explanation reflects noise rather than signal. Returns one row per
    (resample, feature) with mean |SHAP| and the feature's rank.
    """
    from . import config
    from .models import fit_model

    rng = np.random.default_rng(random_state)
    patients = train[config.GROUP_COL].unique()
    frames = []
    for b in range(n_resamples):
        drawn = rng.choice(patients, size=len(patients), replace=True)
        counts = pd.Series(drawn).value_counts()
        boot = train.merge(counts.rename("w"), left_on=config.GROUP_COL, right_index=True)
        boot = boot.loc[boot.index.repeat(boot["w"])].drop(columns="w")
        pipe = fit_model(model_name, boot)
        imp = global_importance(compute_shap(pipe, explain_on, background=train))
        imp["rank"] = np.arange(1, len(imp) + 1)
        imp["resample"] = b
        frames.append(imp)
    return pd.concat(frames, ignore_index=True)


def stability_summary(stab: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """Per feature: mean/min/max rank across resamples and how often it is top-k."""
    g = stab.groupby("feature")
    out = pd.DataFrame(
        {
            "mean_rank": g["rank"].mean(),
            "best_rank": g["rank"].min(),
            "worst_rank": g["rank"].max(),
            "rank_sd": g["rank"].std(ddof=0),
            f"top{top_k}_share": g["rank"].apply(lambda r: float(np.mean(r <= top_k))),
            "mean_abs_shap": g["mean_abs_shap"].mean(),
        }
    ).sort_values("mean_rank")
    return out.reset_index()


def topk_jaccard(stab: pd.DataFrame, k: int = 5) -> float:
    """Average pairwise Jaccard overlap of the top-k feature sets across resamples."""
    sets = [set(g.nsmallest(k, "rank")["feature"]) for _, g in stab.groupby("resample")]
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1 :]]
    return float(np.mean([len(a & b) / len(a | b) for a, b in pairs])) if pairs else float("nan")
