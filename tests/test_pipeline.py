from pathlib import Path

import pandas as pd
import pytest

from src.liver_patient_pipeline import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_models,
    load_dataset,
)


def test_load_dataset_maps_target_and_preserves_features(tmp_path: Path):
    row = {
        **{column: 1.0 for column in NUMERIC_FEATURES},
        "Gender": "Female",
        "Dataset": 1,
    }
    second = {**row, "Gender": "Male", "Dataset": 2}
    path = tmp_path / "sample.csv"
    pd.DataFrame([row, second]).to_csv(path, index=False)

    X, y = load_dataset(path)

    assert list(X.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert y.tolist() == [1, 0]


def test_load_dataset_rejects_unknown_target(tmp_path: Path):
    row = {
        **{column: 1.0 for column in NUMERIC_FEATURES},
        "Gender": "Female",
        "Dataset": 3,
    }
    path = tmp_path / "invalid.csv"
    pd.DataFrame([row]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="only labels 1 and 2"):
        load_dataset(path)


def test_all_models_are_pipelines_with_preprocessing():
    models = build_models()
    assert len(models) == 4
    for pipeline in models.values():
        assert pipeline.steps[0][0] == "preprocess"
        assert pipeline.steps[1][0] == "model"
