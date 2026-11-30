# Model Safety Case: 30-day readmission risk (diabetes inpatients)

> A safety case is a structured argument, backed by evidence, that a system is acceptably safe **for a specific use
> in a specific context**. It also states where that argument stops. All numbers below come from this repository:
> `artifacts/metrics.json`, the notebooks, and the dashboard. Re-run `python -m clinml.train` to regenerate them.

## 1. System and intended use

| | |
|---|---|
| **Decision supported** | Which adult inpatients with diabetes a transitional-care team should call after discharge |
| **Users** | Care-transition nurses and case managers. The score is one input, not a decision |
| **Prediction time** | At discharge, using only information recorded up to then |
| **Output** | 30-day readmission risk (calibrated probability), a class-conditional prediction set, an unfamiliarity flag, and a suggested action: call / no call / defer to clinician / abstain |
| **Model** | XGBoost in a scikit-learn pipeline (logistic regression kept as an interpretable comparator) |
| **Data** | Diabetes 130-US Hospitals 1999–2008 (UCI #296): 99,340 encounters, 69,987 patients after exclusions |
| **Not for** | Denying, delaying or rationing care; individual clinical diagnosis; high-cost interventions (see §5); children; non-diabetic admissions |

## 2. Top-level claim

**Used within the boundaries in §5 and with the safeguards in §6, the model can help prioritise *low-cost*
post-discharge outreach better than calling everyone or no one. It does not systematically mis-state risk for the
groups it was evaluated on.** It is *not* claimed to be accurate enough for individual-level decisions.

## 3. Argument by trustworthiness dimension

| Dimension | Claim | Evidence | Residual risk |
|---|---|---|---|
| **Problem validity** | The target matches the decision, as well as the data allow | Deaths and hospice discharges (2,423 encounters) excluded so "not readmitted" never means "died". Prediction time fixed at discharge | Label counts only readmissions to the same network; readmissions elsewhere and post-discharge deaths are invisible and may differ by group |
| **Predictive performance** | Discrimination is real but modest | Test AUROC **0.675** (95% CI 0.662–0.689, patient-level bootstrap); AUPRC 0.235 = 2.1× base rate; XGBoost beats logistic regression by +0.008 (CI 0.004–0.014) | Ranking is far from perfect: at a 20% alert budget, sensitivity is 39% and PPV 23% |
| | Validation is leak-free | Patient-disjoint splits (0% overlap); preprocessing inside the Pipeline; only pre-discharge features. Leaky variants would have reported AUROC up to **0.786** | Undiscovered leakage in upstream data extraction cannot be ruled out |
| **Generalization** | Performance mostly holds on later patients | Train-past/test-future AUROC **0.659** (vs 0.675) | Calibration drifts: O/E **0.85** on future patients, falling to ≈ 0.80 for a frozen model. Recalibration required (§6). No second site available for true external validation |
| **Calibration** | Predicted risks can be read literally (same period) | O/E **1.00**, calibration slope 1.11, ECE 0.007 | Slope > 1: extreme risks are slightly under-stated |
| **Uncertainty** | Uncertainty is quantified with guarantees | Class-conditional 90% conformal sets cover **91%** of readmitted patients (standard sets: only 13%). Sensitivity ≥ 80% guaranteed (90% confidence) at risk ≥ 7% | Guarantees assume exchangeability; they fail under shift. **No threshold can guarantee PPV ≥ 25%** |
| | Out-of-distribution patients are caught | PCA T²/Q detector flags **2.0%** of test patients; the policy abstains on them | Novelty detection is not exhaustive; rare-but-familiar-looking failures remain |
| **Interpretability** | The main drivers are clinically plausible and stable | Prior inpatient admissions, discharge destination, total prior visits are top-3 in all 5 bootstrap refits; logistic regression agrees (rank correlation 0.70) | Ranks below 3 are unstable (top-5 Jaccard 0.60–0.65 across runs). SHAP describes the model, not causation |
| **Subgroup reliability** | No group is systematically over- or under-estimated | O/E 0.94–1.06 across age groups, 0.97–1.06 across insurance | **AUROC gap 0.13 by age** (80+: 0.594 vs <50: 0.724). Asian patients (n = 116 in test) too few to judge (AUROC CI 0.45–0.83). Unknown-race patients over-predicted (O/E 0.72) |
| **Clinical utility** | Using the model beats default strategies at relevant thresholds | Positive net benefit above treat-all and treat-none at the operating threshold. For a $500 program (20% effective, $15k readmission), the cost-based threshold 16.7% ≈ empirically best (16%), worth ≈ **$3,700 per 100 discharges** | Utility depends on assumed costs and effectiveness, which must be validated locally |

## 4. Known hazards and mitigations

| Hazard | Effect | Mitigation |
|---|---|---|
| Calibration drift over time | Risks over-stated; alert volume shifts | Monthly O/E monitoring; intercept recalibration on recent data |
| Label shift (readmissions become more common) | AUROC unchanged but O/E ≈ 1.7; **invisible** to input-drift monitors | Outcome monitoring is mandatory, not optional |
| Case-mix shift (higher acuity) | Alert volume can triple at a fixed threshold | Monitor alert rate; re-derive threshold from capacity |
| Pipeline failure (e.g. lab feed down) | May be invisible in PSI when the field is usually missing | Per-field missingness monitors |
| Poor ranking for patients 80+ | Missed high-risk elderly patients | Clinician review for 80+; do not use the score to *exclude* elderly patients from outreach |
| Unfamiliar patients | Unknown error rate | Abstain → clinician decides |
| Automation bias | Staff defer to the score | Show uncertainty and the "defer" category; never auto-deny outreach |

## 5. Deployment boundaries

**In scope:** adult inpatients with diabetes at hospitals resembling the training network, for prioritising
**low-cost** outreach (≈ $50–$500 per patient). The patient must be familiar to the model and the monitors must be
green.

**Out of scope, do not use:**
- high-cost programs (break-even risk 67% for a $3,000 program; almost no patient qualifies);
- any use requiring a guaranteed PPV ≥ 25%;
- children and adolescents (under 1% of training data), non-diabetic admissions;
- new hospitals or years without local re-validation and recalibration;
- decisions that *withhold* care from low-risk patients.

## 6. Preconditions and monitoring (retirement triggers)

| Monitor | Frequency | Trigger → action |
|---|---|---|
| O/E on matured 30-day outcomes | monthly | outside 0.8–1.25 → recalibrate; outside 0.7–1.4 → suspend |
| AUROC on matured outcomes | quarterly | below 0.62 → retrain/review |
| Input PSI (top 10 features) / domain-classifier AUC | weekly | PSI > 0.25 or AUC > 0.7 → investigate before next use |
| Unfamiliar-patient rate | weekly | > 5% → investigate population change |
| Alert volume | daily | ±30% vs baseline → check pipeline and threshold |
| Subgroup AUROC / O/E (age, race, sex, insurance) | quarterly | gap > 0.15 or O/E outside 0.8–1.25 for any adequately sized group → review |

## 7. Limitations and open questions

- Data are from 1999–2008 US hospitals and use ICD-9. Current coding (ICD-10) and practice differ.
- No hospital identifiers, so external validation was approximated (temporal split, held-out admission types).
- The unfairness of the *label* itself (who gets readmitted *somewhere we can see*) could not be measured.
- Costs and effectiveness in §3 are illustrative assumptions.
- This is an educational project, not a regulated medical device.
