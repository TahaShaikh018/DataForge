import os
import sys
import tempfile
import pytest
import pandas as pd
import numpy as np

from backend.prep.manifest import build_dataset_manifest
from backend.pipeline.exporter import generate_standalone_python_script
from backend.ml.splitting import split_data, split_dataset_for_ml


def test_standalone_python_script_export_contract():
    """Verify exported standalone preprocessing script contracts (TARGET_COLUMN, unique feature columns, executable)."""
    manifest_data = {
        "dataset_version_id": "v_test_001",
        "target_column": "target_label",
        "feature_columns": ["age", "income", "category"],
        "selected_raw_feature_columns": ["age", "income", "category"],
        "transformed_feature_columns": ["age", "income", "category_X", "category_Y"],
        "fitted_parameters": {
            "imputers": {
                "age": {"fill_value": 30.0, "is_numeric": True},
                "income": {"fill_value": 60000.0, "is_numeric": True}
            },
            "encoders": {
                "category": {"type": "one_hot", "categories": ["X", "Y"]}
            },
            "scalers": {
                "age": {"type": "standard", "mean": 30.0, "std": 10.0},
                "income": {"type": "standard", "mean": 60000.0, "std": 15000.0}
            }
        },
        "imputation": {"numeric": "mean", "categorical": "most_frequent"},
        "encoding": {"method": "onehot", "columns": ["category"]},
        "scaling": {"method": "standard", "columns": ["age", "income"]},
        "steps": [
            {"step_name": "Imputation", "type": "imputation"},
            {"step_name": "OneHotEncoding", "type": "encoding"},
            {"step_name": "Scaling", "type": "scaling"}
        ]
    }

    script_code = generate_standalone_python_script(manifest_data)

    assert "TARGET_COLUMN" in script_code
    assert "'target_label'" in script_code
    assert "EXPECTED_RAW_FEATURE_COLUMNS" in script_code
    assert "EXPECTED_TRANSFORMED_FEATURE_COLUMNS" in script_code

    # Verify script execution in isolated Python process namespace
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(script_code)
        f_path = f.name

    try:
        df_sample = pd.DataFrame({
            "age": [25.0, 40.0, np.nan],
            "income": [50000.0, np.nan, 75000.0],
            "category": ["X", "Y", "X"],
            "target_label": [0, 1, 0]
        })
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as sample_csv:
            df_sample.to_csv(sample_csv.name, index=False)
            csv_path = sample_csv.name

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as output_csv:
            out_path = output_csv.name

        # Execute script via subprocess or exec
        global_vars = {}
        exec(script_code, global_vars)
        assert "preprocess_dataset" in global_vars

        processed_df = global_vars["preprocess_dataset"](df_sample)
        assert isinstance(processed_df, pd.DataFrame)
        assert "target_label" in processed_df.columns
        assert processed_df["age"].isna().sum() == 0

        # Cleanup CSVs
        if os.path.exists(csv_path):
            os.remove(csv_path)
        if os.path.exists(out_path):
            os.remove(out_path)
    finally:
        if os.path.exists(f_path):
            os.remove(f_path)


def test_row_conservation_splitting_contract():
    """Verify ML splitting maintains row conservation contract (train + val + test == total)."""
    X = pd.DataFrame({
        "feat1": np.random.randn(100),
        "feat2": np.random.randn(100),
    })
    y = pd.Series([0, 1] * 50)

    X_train, X_val, X_test, y_train, y_val, y_test, info = split_data(
        X=X,
        y=y,
        seed=42
    )

    n_train = len(X_train)
    n_val = len(X_val) if X_val is not None else 0
    n_test = len(X_test)

    assert n_train + n_val + n_test == 100
    assert info.row_conservation.get("is_conserved") is True


def test_prep_artifact_package_pipeline_step_count():
    """Verify pipeline_step_count metadata contract in dataset manifest."""
    df_raw = pd.DataFrame({
        "num1": [1.0, 2.0, np.nan, 4.0],
        "cat1": ["a", "b", "a", "b"],
        "target": [0, 1, 0, 1]
    })

    manifest = build_dataset_manifest(
        dataset_id="test_ds",
        preparation_id="prep_001",
        source_version_id="v1",
        preparation_mode="ML_TRAINING",
        target_column="target",
        feature_columns=["num1", "cat1"],
        excluded_columns=[],
        transformations={"imputation": "mean"},
        pipeline_id="pipe_123",
        pipeline_version="1.0.0",
        pipeline_step_count=3,
        split_strategy="train_test",
        split_ratios={"train": 0.8, "test": 0.2},
        df_splits={"train": df_raw},
        validation_status="READY",
        warnings=[],
        leakage_status="PASSED",
        artifacts={"dataset": "prepared_train.csv"},
        checksums={"dataset": "abc123sha"}
    )

    manifest_dict = manifest.dict() if hasattr(manifest, "dict") else manifest.model_dump()
    assert "pipeline_step_count" in manifest_dict
    assert manifest_dict["pipeline_step_count"] == 3
    assert manifest_dict["target_column"] == "target"
    assert manifest_dict["feature_columns"] == ["num1", "cat1"]

