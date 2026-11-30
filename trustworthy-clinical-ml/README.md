# Trustworthy Clinical ML

**When is a machine-learning prediction trustworthy enough to inform a decision?**

An end-to-end clinical ML project that builds a 30-day hospital-readmission risk model for patients with diabetes,
then tests it against eight dimensions of trustworthiness. The results ship as an interactive **clinical ML safety
dashboard** (Streamlit) and a **Model Safety Case**. Built on 100k real hospital encounters (UCI Diabetes 130-US
Hospitals, 1999–2008).

![Trust report card](docs/img/overview.png)

| Python · pandas · NumPy | scikit-learn · XGBoost | SHAP · MAPIE | Matplotlib · Seaborn · Altair | Streamlit | pytest · GitHub Actions |
|---|---|---|---|---|---|

---

## What it shows

A good prediction model is not automatically a good decision system. Each dimension below is measured, not
asserted (test set: 19,773 encounters from 13,998 patients never seen in training).

| # | Dimension | Question | What this project found |
|---|---|---|---|
| 1 | **Problem validity** | Are we predicting the right thing? | Patients who died or went to hospice must be excluded, or "not readmitted" partly means "died". HbA1c testing ranges from 8% to 25% by admission route and age: *measurement reflects workflow*. The label is a proxy, which a cost-vs-need simulation (after Obermeyer et al., 2019) shows can encode access inequity |
| 2 | **Predictive performance** | Does it predict accurately? | XGBoost AUROC **0.675** (95% CI 0.662–0.689) vs logistic regression 0.667, on patient-disjoint splits. One innocent-looking leaky feature would have reported **0.786** |
| 3 | **Generalization** | Does it hold in new settings? | `encounter_id` was verified to be chronological using FDA drug dates. The data even show the 2007 rosiglitazone safety warning. Train-past/test-future AUROC **0.659**; calibration drifts to O/E **0.85** |
| 4 | **Calibration** | Do probabilities match outcomes? | O/E **1.00**, ECE 0.007. Class weighting silently inflates risk several-fold; recalibration repairs it |
| 5 | **Uncertainty** | How sure should we be? | Standard 90% conformal sets (MAPIE) cover 90% of patients but only **13%** of readmitted ones; per-class sets fix this (**91%**). Risk control shows sensitivity ≥ 80% *can* be guaranteed while PPV ≥ 25% **cannot**. A PCA detector flags the 2% of patients unlike anyone in training |
| 6 | **Interpretability** | What drives the output? | Prior admissions, discharge destination and prior visits dominate (SHAP and logistic regression agree). The top 3 are stable across bootstrap refits; ranks below that reshuffle |
| 7 | **Subgroup reliability** | Does it hold across patient groups? | Calibration holds across groups, but AUROC falls from **0.72** (<50) to **0.59** (80+). Some groups are too small to judge (Asian patients: n = 116, CI 0.45–0.83) |
| 8 | **Clinical utility** | Would it improve a decision? | Thresholds follow from costs: for a $500 program the cost-based threshold (16.7%) matches the empirically best one. A $3,000 program never pays off, so the right decision is *not to use the model* |

The dashboard turns all of this into a **trust report card** and a **patient view**. The patient view gives risk,
prediction set, unfamiliarity, SHAP explanation, and a suggested action: *call*, *no call*, *defer to a clinician*,
or *abstain*.

<table><tr>
<td><img src="docs/img/patient.png" alt="Patient view"></td>
<td><img src="docs/img/uncertainty.png" alt="Uncertainty and risk control"></td>
</tr><tr>
<td><img src="docs/img/generalization.png" alt="Generalization and shift"></td>
<td><img src="docs/img/decision.png" alt="Decision support"></td>
</tr></table>

## Project structure

```
trustworthy-clinical-ml/
├── src/clinml/                 # reusable package
│   ├── data.py                 # download, cohort rules, patient-level & temporal splits, drug-date clock
│   ├── features.py             # ICD-9 grouping, engineered features, sklearn preprocessing
│   ├── models.py               # model zoo, patient-grouped CV, randomised search
│   ├── evaluation.py           # AUROC/AUPRC, calibration, decision curves, patient-level bootstrap CIs
│   ├── dimred.py               # PCA analyses + unfamiliar-patient detector (T² / Q)
│   ├── los.py                  # length-of-stay regression + conformal intervals
│   ├── fairness.py             # subgroup audits and disparity summaries
│   ├── explain.py              # SHAP, odds ratios, explanation stability
│   ├── uncertainty.py          # MAPIE conformal sets (standard / Mondrian / per class), risk control
│   ├── leakage.py              # leaky-vs-correct experiments
│   ├── shift.py                # deployment-shift simulator, PSI, domain classifier
│   ├── proxy.py                # proxy-target (cost vs need) simulation
│   ├── decision.py             # cost-based thresholds, action policy
│   └── train.py                # end-to-end pipeline → artifacts/
├── notebooks/                  # 7 narrative notebooks (outputs included)
├── app/                        # Streamlit dashboard (10 pages)
├── artifacts/                  # trained models, test predictions, result tables
├── docs/MODEL_SAFETY_CASE.md   # intended use, evidence, risks, deployment boundaries
└── tests/                      # pytest suite on synthetic data (no download needed)
```

## Notebooks

| Part | Notebook | Topics |
|---|---|---|
| 1 · Preparation | [01 Data & problem validity](notebooks/01_data_and_problem_validity.ipynb) | cohort, EDA, missingness, measurement bias, representation, drug-date clock, proxy targets |
| 2 · Modeling | [02 Features, PCA & models](notebooks/02_features_pca_and_models.ipynb) | ICD-9 grouping, pipelines, PCA, model comparison, length-of-stay regression |
| 2 · Modeling | [03 Validation, tuning & leakage](notebooks/03_validation_tuning_and_leakage.ipynb) | split design, L1/L2 paths, randomised search, bootstrap CIs, leakage, temporal validation |
| 3 · Trustworthiness | [04 Calibration & shift](notebooks/04_calibration_and_shift.ipynb) | reliability, recalibration, temporal drift, deployment simulator, monitoring plan |
| 3 · Trustworthiness | [05 Uncertainty & risk control](notebooks/05_uncertainty_and_risk_control.ipynb) | MAPIE conformal sets & intervals, risk control, unfamiliar patients |
| 3 · Trustworthiness | [06 Interpretability & subgroups](notebooks/06_interpretability_and_subgroups.ipynb) | odds ratios, SHAP, explanation stability, subgroup audit, race as an input |
| 4 · Development | [07 Decision support & failure modes](notebooks/07_decision_support_and_failure_modes.ipynb) | decision curves, cost-based thresholds, action policy, failure-mode analysis |

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/trustworthy-clinical-ml.git
cd trustworthy-clinical-ml
python -m venv .venv && source .venv/bin/activate      # Python 3.11+
pip install -r requirements.txt && pip install -e . --no-deps
```

```bash
python -m clinml.train            # download data, train, evaluate (~2 min); add --tune for the hyperparameter search (~8 min)
streamlit run app/streamlit_app.py
pytest                            # 49 tests on synthetic data
```

The trained artifacts are committed, so the dashboard starts instantly. If your library versions differ, it rebuilds
them on first launch. **Colab:** open any notebook, set `REPO_URL` in the first cell, and run all.
**Deploy:** push to GitHub, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) with main
file `app/streamlit_app.py`.

## Methods in brief

- **Cohort:** 101,766 encounters → 99,340 after excluding deaths/hospice and invalid records; target = readmitted
  within 30 days (11.4%).
- **Validation:** train / calibration / test = 60 / 20 / 20, disjoint by patient; `StratifiedGroupKFold` for CV and
  tuning; test touched once; patient-level (cluster) bootstrap for all CIs.
- **Models:** regularised logistic regression and XGBoost in sklearn Pipelines; randomised search (25 candidates × 5
  grouped folds).
- **Trustworthiness toolkit:** reliability diagrams, calibration slope/intercept, decision-curve analysis, SHAP
  (Tree/Linear), MAPIE split-conformal classification and regression, MAPIE risk control (Learn-then-Test), PCA-based
  novelty detection, PSI and domain-classifier drift detection, subgroup audits with bootstrap CIs.

## Limitations

1999–2008 US data, ICD-9 coding, no hospital identifiers (so external validation is approximated), and a proxy label.
This is an educational project and not a medical device. See the [Model Safety Case](docs/MODEL_SAFETY_CASE.md) for
deployment boundaries.

## Acknowledgments and references

- Project scope inspired by the Michigan Data Science Team's public *Trustworthy Healthcare ML* project description.
  This is an independent implementation, not affiliated with MDST.
- Data: Strack B. et al. (2014). *Impact of HbA1c measurement on hospital readmission rates.* BioMed Research
  International. [UCI repository #296](https://archive.ics.uci.edu/dataset/296) (CC BY 4.0).
- Obermeyer Z. et al. (2019). *Dissecting racial bias in an algorithm used to manage the health of populations.* Science.
- Van Calster B. et al. (2019). *Calibration: the Achilles heel of predictive analytics.* BMC Medicine.
- Vickers A. & Elkin E. (2006). *Decision curve analysis.* Medical Decision Making.
- Angelopoulos A. & Bates S. (2023). *Conformal prediction: a gentle introduction.* / Angelopoulos et al. (2021).
  *Learn then Test.*
- Kleinberg J., Mullainathan S. & Raghavan M. (2016). *Inherent trade-offs in the fair determination of risk scores.*

MIT License (code). Data © original authors, CC BY 4.0.
