"""clinml: a small toolkit for building and auditing clinical risk models.

Case study: 30-day hospital readmission for patients with diabetes
(UCI Diabetes 130-US Hospitals, 1999-2008).

Modules
-------
config       paths, cohort rules, feature lists, default hyperparameters
data         download, cohort definition, patient-level splits
features     ICD-9 grouping, engineered features, sklearn preprocessing
models       model zoo, patient-grouped CV, hyperparameter tuning
evaluation   discrimination, calibration, thresholds, decision curves, bootstrap CIs
fairness     subgroup audits and disparity summaries
explain      SHAP and coefficient-based explanations
uncertainty  conformal prediction sets (MAPIE) incl. group-conditional coverage
leakage      experiments that show how leakage inflates performance
shift        dataset-shift simulation and drift detection
proxy        proxy-target (label choice) bias simulation
"""

__version__ = "0.1.0"
