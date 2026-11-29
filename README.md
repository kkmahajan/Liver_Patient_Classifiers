# Indian Liver Patient Classification

An educational machine-learning project that compares classification models on the Indian Liver Patient dataset. The repository keeps the original exploratory notebook and adds a reproducible, leakage-safe Python pipeline.

> **Important:** This is a learning and experimentation project, not a medical device or clinical decision-support system. It must not be used to diagnose, screen, or guide treatment.

## Repository contents

| Path | Purpose |
|---|---|
| `indian_liver_patient.csv` | Source dataset currently stored in this repository |
| `liver_patients.ipynb` | Original exploratory notebook and classifier experiments |
| `src/liver_patient_pipeline.py` | Reproducible training, cross-validation, evaluation, and model export |
| `tests/test_pipeline.py` | Basic data-contract and pipeline tests |
| `requirements.txt` | Python dependencies |

## Dataset

The committed CSV contains 583 records and 11 columns: 9 numeric measurements, gender, and the `Dataset` target. The current file contains:

- Dataset label 1: 416 records
- Dataset label 2: 167 records
- 4 blank cells
- 13 repeated rows after the first occurrence

The pipeline maps label 1 to the positive class and label 2 to the negative class. Confirm the source dataset's label definition and provenance before interpreting results. Repeated records are reported here but are not silently removed; whether they are true duplicate patients cannot be determined from the available columns.

## Why the pipeline is different from the original notebook

The original notebook is retained as a historical exploratory artifact. The new pipeline addresses key methodological issues:

- Splits data before fitting preprocessing steps.
- Uses a stratified holdout split and stratified 5-fold cross-validation.
- Imputes missing values inside a scikit-learn pipeline.
- One-hot encodes gender and scales numeric features.
- Compares multiple models using balanced accuracy, precision, recall, F1, and ROC AUC, not accuracy alone.
- Selects the model using mean cross-validation balanced accuracy, then reports holdout metrics separately.
- Uses a fixed random seed for reproducibility.

No claim of clinical validity or generalization to other populations is made. The dataset is small and imbalanced; results can vary with the split and may be affected by repeated records.

## Setup

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the model comparison

Run from the repository root:

```bash
python -m src.liver_patient_pipeline --data indian_liver_patient.csv
```

Generated artifacts are written to `artifacts/`:

- `model_comparison.csv`: cross-validation and holdout metrics for each model
- `evaluation.json`: classification report and confusion matrix for the selected model
- `best_model.joblib`: fitted preprocessing + estimator pipeline

The selected model is chosen by cross-validation balanced accuracy. Do not treat that selection as evidence that it is clinically superior.

## Run tests

```bash
python -m pytest -q
```

## Models compared

- Logistic Regression (class-weighted)
- K-Nearest Neighbors
- RBF Support Vector Machine (class-weighted)
- Random Forest (balanced subsampling weights)

All models receive the same preprocessing within their own pipeline to prevent information leakage.

## Next engineering improvements

1. Verify dataset source, license, label semantics, and patient-level identifiers.
2. Investigate repeated records and determine whether patient-level grouping is possible.
3. Add calibration and decision-threshold analysis based on an explicit use case.
4. Add permutation importance and model diagnostics.
5. Add CI to install dependencies, run tests, and execute a smoke training run.
6. Add a clean notebook that consumes the same pipeline rather than duplicating model logic.
