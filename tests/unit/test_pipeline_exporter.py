import os
import sys
import subprocess
import pytest
import pandas as pd
import numpy as np

from backend.pipeline.builder import build_preprocessing_pipeline
from backend.pipeline.executor import fit_and_transform_pipeline
from backend.pipeline.exporter import generate_pipeline_manifest, generate_standalone_python_script
from backend.ml.config import TransformationsConfig

def test_pipeline_exporter_equivalence(tmp_path):
    """EQUIVALENCE PROOF: Validates that generated standalone preprocessing_pipeline.py produces identical outputs to in-memory engine."""
    df_train = pd.DataFrame({
        "Age": [22.0, 38.0, 26.0, 35.0, 54.0],
        "Fare": [7.25, 71.28, 7.92, 53.10, 51.86],
        "Sex": ["male", "female", "female", "female", "male"],
        "Survived": [0, 1, 1, 1, 0]
    })
    
    df_test = pd.DataFrame({
        "Age": [27.0, 14.0],
        "Fare": [8.05, 11.24],
        "Sex": ["male", "female"],
        "Survived": [0, 1]
    })

    X_train = df_train.drop(columns=["Survived"])
    y_train = df_train["Survived"]
    X_test = df_test.drop(columns=["Survived"])

    cfg = TransformationsConfig(
        imputation={"Age": "median", "Fare": "mean"},
        encoding={"Sex": "one_hot"},
        scaling={"Age": "standard", "Fare": "minmax"}
    )

    retained = ["Age", "Fare", "Sex"]
    steps = build_preprocessing_pipeline(retained, cfg)
    X_tr_trans, _, X_te_trans, fitted_steps, fitted_params, lineage = fit_and_transform_pipeline(steps, X_train, None, X_test)

    # Re-attach target for ground truth
    internal_output = X_te_trans.copy()
    internal_output["Survived"] = df_test["Survived"].values

    # Generate Manifest & Standalone Python Code
    manifest = generate_pipeline_manifest(
        dataset_id="ds_test_export",
        dataset_version="v2",
        parent_version="v1",
        random_seed=42,
        target_info={"column": "Survived", "type": "binary_classification"},
        split_info={"strategy": "random"},
        feature_columns=list(X_te_trans.columns),
        excluded_columns=[],
        steps=fitted_steps,
        fitted_parameters=fitted_params,
        feature_lineage=lineage
    )

    script_code = generate_standalone_python_script(manifest)
    
    script_file = tmp_path / "preprocessing_pipeline.py"
    script_file.write_text(script_code, encoding="utf-8")

    test_csv = tmp_path / "test_input.csv"
    output_csv = tmp_path / "test_output.csv"
    df_test.to_csv(test_csv, index=False)

    # Execute exported script via python subprocess
    proc = subprocess.run(
        [sys.executable, str(script_file), str(test_csv), str(output_csv)],
        capture_output=True,
        text=True
    )
    assert proc.returncode == 0, f"Script execution failed: {proc.stderr}"
    assert output_csv.exists()

    exported_output = pd.read_csv(output_csv)

    # EQUIVALENCE ASSERTIONS
    assert list(exported_output.columns) == list(internal_output.columns)
    assert len(exported_output) == len(internal_output)

    for col in internal_output.columns:
        np.testing.assert_allclose(
            exported_output[col].to_numpy(),
            internal_output[col].to_numpy(),
            rtol=1e-5,
            err_msg=f"Column '{col}' output mismatch between in-memory engine and exported script!"
        )
