# ML Engineering Platform — Future Implementation Plan

**Project:** Liver Patient Classifiers  
**Objective:** Engineering-oriented ML project  
**Dataset strategy:** Replace the current Indian Liver Patient Dataset (ILPD) as the primary training dataset  
**Status:** Planned — implementation has not started  
**Planning baseline:** 2026-11-29

---

## 1. Project direction

Evolve this repository from a small, single-purpose classification example into a reproducible, testable and deployable ML engineering platform.

Primary success criteria:
- Trustworthy data provenance and validation.
- Reproducible training and evaluation.
- Modular components with explicit contracts.
- Automated tests and CI.
- Traceability from source data and code to model artifact.
- A prediction service with operational monitoring.

A higher accuracy score alone is not a project success criterion. This is an engineering demonstration, not a clinically validated diagnostic system.

## 2. Dataset replacement strategy

The existing ILPD dataset must not remain the primary dataset for the next iteration. Do not simply substitute a larger CSV without qualifying it.

### Candidate investigation

| Candidate | Intended role | Qualification concern |
|---|---|---|
| Extended Liver Disease dataset (reported at approximately 30K records) | First candidate to investigate | Independently verify original source, licensing, collection period, label definitions, patient independence, duplicates and possible synthetic/combined records |
| UCI HCV dataset | Alternative if the prediction task is explicitly hepatitis-related | Only 615 records; donor, hepatitis, fibrosis and cirrhosis categories represent a different task from general liver disease classification |
| MIMIC-IV | Longer-term clinical-data engineering option | Credentialing, required training and data-use agreement; not a drop-in public CSV |

**No replacement dataset is approved yet.** Candidate size or publication date is not proof of data quality or recency.

### Dataset acceptance checklist

A candidate can be approved only after documenting:

1. Original source and stable download location.
2. Explicit license and permitted use/redistribution.
3. Collection period or a clear statement that it is unknown.
4. Unit of observation and whether records are independent patients.
5. Target definition, label provenance and class semantics.
6. Feature definitions, units and measurement context.
7. Missing values, invalid values, duplicates and suspicious records.
8. Potential target leakage and post-outcome variables.
9. Population coverage and known sampling limitations.
10. Reproducible download/version identifier and SHA-256 checksum.

Do not combine ILPD, HCV and another dataset merely to increase row count. Their target definitions and populations are not interchangeable.

### Data handling rules

- Keep raw source data immutable.
- Do not commit restricted, licensed or sensitive patient-level data to Git.
- Store source instructions and metadata in `data/README.md`.
- Store dataset version, checksum and assessment in experiment metadata.
- Make cleaning and exclusion decisions explicit and testable.
- Preserve an audit trail for every transformation.

## 3. Target architecture

Separate the pipeline into components with clear responsibilities:

- **Ingestion:** acquire or load a versioned dataset.
- **Validation:** enforce schema, type, range, missingness and target contracts.
- **Preprocessing:** fit transformations on training data only.
- **Training:** train registered candidate models from configuration.
- **Evaluation:** calculate metrics and produce error analysis.
- **Artifact management:** save model, metadata, configuration and checksums.
- **Serving:** load a validated model and expose prediction contracts.
- **Monitoring:** record service health, latency and input-quality signals.

### Proposed repository structure

```text
Liver_Patient_Classifiers/
├── .github/workflows/
│   └── ci.yml
├── configs/
│   └── experiment.yaml
├── data/
│   └── README.md
├── docs/
│   ├── architecture/
│   ├── data/
│   └── ML-ENGINEERING-ROADMAP.md
├── src/
│   ├── data/
│   │   ├── ingestion.py
│   │   └── validation.py
│   ├── features/
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── registry.py
│   │   └── training.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── reporting.py
│   ├── serving/
│   └── pipeline.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── contract/
├── artifacts/
├── requirements.txt
└── README.md
```

This is a target structure, not a requirement to create every directory immediately. Introduce modules incrementally and avoid unnecessary abstraction.

## 4. Implementation milestones

### M1 — Dataset discovery and qualification

**Work**
- Obtain candidate data from its original source.
- Record provenance, license, collection period and checksum.
- Profile schema, types, missingness, class balance and distributions.
- Investigate exact and near duplicates and patient-level independence.
- Review target semantics and leakage risks.
- Write a dataset assessment with a clear accept/reject decision.

**Deliverables**
- `docs/data/dataset-assessment.md`
- `data/README.md`
- Reusable data validation module and tests.

**Exit criteria**
- Dataset is approved against the acceptance checklist.
- The intended prediction task and limitations are unambiguous.
- Data access and use comply with the source license.

### M2 — Modular ML architecture

**Work**
- Separate ingestion, validation, preprocessing, training and evaluation.
- Define typed inputs/outputs and component contracts.
- Move runtime choices into configuration where appropriate.
- Keep preprocessing inside scikit-learn pipelines to prevent leakage.

**Exit criteria**
- Components can be tested independently.
- A pipeline run is reproducible from documented inputs and configuration.

### M3 — Training and experimentation

**Initial candidate models**
- Logistic Regression
- Random Forest
- Extra Trees
- HistGradientBoosting
- Gradient Boosting
- XGBoost, only if dependency compatibility and dataset characteristics justify it

**Work**
- Retain simple baselines.
- Add controlled hyperparameter tuning.
- Compare scaling and justified feature-engineering strategies.
- Track random seeds, parameters, data version and code revision.
- Avoid neural networks unless evidence supports their use.

**Exit criteria**
- Each experiment can be reproduced.
- Results are recorded consistently.
- Model selection is not based on a single favourable split.

### M4 — Evaluation and model quality

**Metrics**
- Accuracy and balanced accuracy
- Precision, recall/sensitivity and specificity
- F1
- ROC-AUC and PR-AUC
- Confusion matrix
- Calibration curve and Brier score where probability estimates are used

**Validation controls**
- Keep final holdout data untouched during tuning and model selection.
- Use stratified cross-validation where appropriate.
- Consider repeated or nested cross-validation when data size and compute budget justify it.
- Report uncertainty and subgroup limitations.
- Inspect false positives and false negatives.
- Assess calibration and decision thresholds; do not assume 0.5 is optimal.

**Exit criteria**
- Evaluation report explains performance, uncertainty and limitations.
- No test-set leakage is identified.
- The selected model meets documented acceptance criteria.

### M5 — MLOps and CI/CD

**Work**
- Add unit, integration and data-contract tests.
- Run tests and quality checks in GitHub Actions.
- Validate dataset schema before training.
- Generate model artifacts and machine-readable evaluation reports.
- Record dataset version, code commit, configuration, dependencies and random seed.
- Generate and verify artifact checksums.
- Add model loading and prediction smoke tests.

**Exit criteria**
- CI validates code and pipeline contracts.
- Every model artifact is traceable to its inputs and training run.
- A failed or incomplete required validation cannot be reported as a successful model release.

### M6 — Prediction service and monitoring

**Work**
- Expose predictions through FastAPI.
- Validate request schemas and reject invalid inputs.
- Return model/version metadata.
- Add structured logs and latency/health metrics.
- Monitor input data quality and drift.
- Monitor predictive performance only when reliable ground-truth labels become available.

**Exit criteria**
- The service can load a validated artifact and serve tested requests.
- Operational signals and model version are observable.
- Monitoring does not claim model degradation or clinical performance without supporting labels and evidence.

## 5. Engineering standards

| Area | Standard |
|---|---|
| Data | Raw data is immutable; transformations are explicit |
| Provenance | Track source, version and checksum |
| Reproducibility | Track code, config, dependencies and random seed |
| Leakage | Fit preprocessing only on training folds |
| Validation | Never tune against the final holdout |
| Experiments | Record parameters, metrics and dataset identity |
| Artifacts | Version model and metadata together |
| Testing | Cover unit, integration, data and prediction contracts |
| CI | Required checks must complete successfully |
| Deployment | Serve the exact artifact that passed validation |
| Monitoring | Separate data quality, service health and model performance |

## 6. Git and delivery strategy

- Keep the existing `improve/ml-pipeline` work and its PR separate.
- Implement this roadmap on `feature/ml-engineering-platform`.
- Do not merge into `master` without explicit approval.
- Deliver one milestone at a time through reviewable commits.
- Update this roadmap with status, decisions and evidence as milestones complete.
- Do not mark a milestone complete solely because code was written; attach test or validation evidence.

## 7. Current baseline and next action

The existing improvement branch has a modular training pipeline, dependency file, CI workflow and three unit tests. The local environment was validated with Python 3.14.0 and all three tests passed.

That baseline does not yet qualify a replacement dataset or prove the complete model-training workflow on every supported environment.

**Next action: M1 — Dataset discovery and qualification.** Do not start model tuning or replace the current dataset in code until a candidate passes the acceptance checklist.

---

## 8. Definition of done

The project is considered complete when:

- A defensible replacement dataset and prediction task are documented.
- Data ingestion and validation are reproducible.
- Training and evaluation are modular and tested.
- Experiments and artifacts are traceable.
- CI enforces the required checks.
- A validated model can be served through an API.
- Service and data-quality monitoring are demonstrated.
- README and architecture documentation explain how to reproduce the workflow.
- All limitations are explicit, including the fact that the project is not clinically validated.
