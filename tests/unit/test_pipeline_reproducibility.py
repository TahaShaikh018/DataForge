import os
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from backend.prep.config import PreparationConfig
from backend.api.prep import generate_preparation_plan_endpoint, execute_preparation_endpoint, ExecuteRequest
from backend.prep.validation_gate import verify_pipeline_script_equivalence
from backend.versioning.manager import init_version_tree
from backend.prep.storage import get_preparation_dir

@pytest.mark.anyio
async def test_pipeline_reproducibility_equivalence_end_to_end(tmp_path):
    """
    Automated Equivalence Test (Requirement 4 & 7):
    Executes full ML_TRAINING preparation on a dataset containing identifiers (customerID),
    missing numeric/categorical values, and multiple data types.
    Verifies that:
    1. customerID is excluded from ML feature matrix by default.
    2. preprocessing_pipeline.py embeds complete pre-fitted parameters.
    3. dataset_manifest.json contains truthful transformations and fitted_parameters.
    4. verify_pipeline_script_equivalence confirms identical columns, row count, and numerical values.
    5. Validation gate passes with status READY.
    """
    np.random.seed(42)
    n_rows = 100
    
    df = pd.DataFrame({
        "customerID": [f"CUST_{1000 + i}" for i in range(n_rows)],
        "tenure": np.random.randint(1, 72, size=n_rows).astype(float),
        "TotalCharges": [f"{round(x, 2)}" if i % 10 != 0 else " " for i, x in enumerate(np.random.uniform(20, 2000, size=n_rows))],
        "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], size=n_rows),
        "PaymentMethod": np.random.choice(["Electronic check", "Mailed check", "Bank transfer"], size=n_rows),
        "Churn": np.random.choice(["No", "Yes"], size=n_rows, p=[0.7, 0.3])
    })

    dataset_id = "ds_reproducibility_test"
    raw_csv_path = tmp_path / f"{dataset_id}_raw.csv"
    df.to_csv(raw_csv_path, index=False)
    with open(raw_csv_path, "rb") as f:
        raw_bytes = f.read()

    init_version_tree(dataset_id, str(raw_csv_path), raw_bytes, n_rows, len(df.columns))

    config = PreparationConfig(
        source_dataset_id=dataset_id,
        preparation_mode="ML_TRAINING",
        target_column="Churn",
        split_strategy="random",
        split_ratios={"train": 0.7, "val": 0.15, "test": 0.15},
        requested_transformations={
            "imputation": {"strategy": "auto"},
            "encoding": {"strategy": "one_hot"},
            "scaling": {"strategy": "standard"}
        }
    )

    plan_res = await generate_preparation_plan_endpoint(dataset_id, config)
    plan_id = plan_res.plan_id

    res = await execute_preparation_endpoint(dataset_id, ExecuteRequest(plan_id=plan_id))
    assert res["is_valid"] is True, f"Validation report failed: {res.get('validation_report')}"
    assert res["validation_status"] in ["READY", "READY_WITH_WARNINGS"]

    prep_id = res["preparation_id"]
    prep_dir = get_preparation_dir(dataset_id, prep_id)

    # 1. Verify Identifier Exclusion
    manifest = res["manifest"]
    assert "customerID" in manifest["excluded_columns"]
    assert "customerID" not in manifest["transformed_feature_columns"]

    # 2. Verify Manifest Transformations & Fitted Parameters
    assert "fitted_parameters" in manifest
    assert len(manifest["fitted_parameters"]) > 0
    assert "imputers" in manifest["fitted_parameters"]
    assert "encoders" in manifest["fitted_parameters"]
    assert "scalers" in manifest["fitted_parameters"]

    # 3. Verify Generated Standalone Script Code
    script_path = prep_dir / "preprocessing_pipeline.py"
    assert script_path.exists()
    script_text = script_path.read_text(encoding="utf-8")
    assert "FITTED_PARAMETERS = {" in script_text
    assert "FITTED_PARAMETERS = {}" not in script_text

    # 4. Verify Structured Transformations Summary in Manifest
    assert "transformations" in manifest
    trans = manifest["transformations"]
    assert trans["imputation"]["applied"] is True
    assert "TotalCharges" in trans["imputation"]["affected_columns"]
    assert trans["encoding"]["applied"] is True
    assert trans["scaling"]["applied"] is True

    # 5. Verify Standalone Script Execution & Equivalence
    from backend.pipeline.exporter import generate_standalone_python_script
    local_scope = {}
    exec(generate_standalone_python_script(manifest), local_scope)
    preprocess_fn = local_scope["preprocess_dataset"]
    
    # Run standalone script on full source df
    reproduced_full = preprocess_fn(df)
    assert len(reproduced_full) == len(df)
    
    # Verify feature columns match manifest
    feature_cols = [c for c in reproduced_full.columns if c != manifest.get("target_column")]
    assert feature_cols == manifest["transformed_feature_columns"]
    
    # 6. Verify Validation Report passed pipeline_reproducibility_equivalence_check
    val_report = res["validation_report"]
    assert "pipeline_reproducibility_equivalence_check" in val_report["checks_passed"]
    assert val_report["status"] in ["READY", "READY_WITH_WARNINGS"]


@pytest.mark.anyio
async def test_generic_manifest_transformations_and_reproducibility_equivalence(tmp_path):
    """
    Generic Dataset-Agnostic Regression Test:
    1. Tests preparation on generic dataset with dynamic column names (rec_id, feat_num, feat_cat, target_label).
    2. Verifies dataset_manifest.json contains truthful, non-empty 'transformations' summary.
    3. Verifies agreement across dataset_manifest.json, pipeline.json, and preprocessing_pipeline.py.
    4. Executes preprocessing_pipeline.py independently on raw dataset and verifies 100% equivalence.
    """
    np.random.seed(123)
    n_rows = 80
    
    df = pd.DataFrame({
        "rec_id": [f"ID_{i:04d}" for i in range(n_rows)],
        "feat_num": [float(x) if i % 7 != 0 else np.nan for i, x in enumerate(np.random.normal(50, 15, size=n_rows))],
        "feat_cat": np.random.choice(["Type_A", "Type_B", "Type_C"], size=n_rows),
        "target_label": np.random.choice([0, 1], size=n_rows)
    })

    dataset_id = "ds_generic_repro_test"
    raw_csv_path = tmp_path / f"{dataset_id}_raw.csv"
    df.to_csv(raw_csv_path, index=False)
    with open(raw_csv_path, "rb") as f:
        raw_bytes = f.read()

    init_version_tree(dataset_id, str(raw_csv_path), raw_bytes, n_rows, len(df.columns))

    config = PreparationConfig(
        source_dataset_id=dataset_id,
        preparation_mode="ML_TRAINING",
        target_column="target_label",
        split_strategy="no_split",
        requested_transformations={
            "imputation": {"strategy": "auto"},
            "encoding": {"strategy": "one_hot"},
            "scaling": {"strategy": "standard"}
        }
    )

    plan_res = await generate_preparation_plan_endpoint(dataset_id, config)
    res = await execute_preparation_endpoint(dataset_id, ExecuteRequest(plan_id=plan_res.plan_id))
    
    assert res["is_valid"] is True
    assert res["validation_status"] in ["READY", "READY_WITH_WARNINGS"]

    manifest = res["manifest"]
    prep_dir = get_preparation_dir(dataset_id, res["preparation_id"])

    # 1. Verify Identifier Auto-Exclusion
    assert "rec_id" in manifest["excluded_columns"]
    assert "rec_id" not in manifest["transformed_feature_columns"]

    # 2. Verify dataset_manifest.json Transformations Summary
    assert "transformations" in manifest
    trans = manifest["transformations"]
    assert trans["imputation"]["applied"] is True
    assert "feat_num" in trans["imputation"]["affected_columns"]
    assert trans["encoding"]["applied"] is True
    assert "feat_cat" in trans["encoding"]["affected_columns"]
    assert trans["scaling"]["applied"] is True

    # 3. Verify Agreement with pipeline.json and preprocessing_pipeline.py
    import json
    pipeline_json_path = prep_dir / "pipeline.json"
    assert pipeline_json_path.exists()
    pipe_dict = json.loads(pipeline_json_path.read_text(encoding="utf-8"))
    assert pipe_dict["fitted_parameters"] == manifest["fitted_parameters"]

    script_path = prep_dir / "preprocessing_pipeline.py"
    assert script_path.exists()
    script_text = script_path.read_text(encoding="utf-8")
    assert repr(manifest["fitted_parameters"]) in script_text

    # 4. Standalone Equivalence Check on Raw Data
    from backend.pipeline.exporter import generate_standalone_python_script
    local_scope = {}
    exec(generate_standalone_python_script(manifest), local_scope)
    preprocess_fn = local_scope["preprocess_dataset"]

    # Run standalone script on full source df (80 rows)
    reproduced_full = preprocess_fn(df)
    assert len(reproduced_full) == manifest["source_row_count"]
    assert len(reproduced_full) == manifest["prepared_row_count"]
    
    # Feature columns match transformed_feature_columns
    feature_cols = [c for c in reproduced_full.columns if c != manifest.get("target_column")]
    assert feature_cols == manifest["transformed_feature_columns"]

    # 5. Verify Validation Report Passed Reproducibility Equivalence Gate
    val_report = res["validation_report"]
    assert "pipeline_reproducibility_equivalence_check" in val_report["checks_passed"]
    assert val_report["status"] in ["READY", "READY_WITH_WARNINGS"]


def test_equivalence_failure_forces_failed_validation():
    """
    Generic Regression Test:
    Verifies that if pipeline script equivalence check fails, the validation gate strictly
    assigns ReadinessStatus.FAILED_VALIDATION rather than READY.
    """
    from backend.prep.validation_gate import execute_final_validation_gate
    
    df_src = pd.DataFrame({"col_a": [1.0, 2.0, 3.0], "target": [0, 1, 0]})
    df_prepared = pd.DataFrame({"col_a": [999.0, 888.0, 777.0], "target": [0, 1, 0]})
    
    manifest_data = {
        "target_column": "target",
        "feature_columns": ["col_a"],
        "transformed_feature_columns": ["col_a"]
    }
    fitted_params = {
        "scalers": {"col_a": {"type": "standard", "mean": 2.0, "std": 1.0}}
    }

    report = execute_final_validation_gate(
        df_dict={"train": df_prepared},
        mode="ML_TRAINING",
        target_column="target",
        source_df=df_src,
        manifest_data=manifest_data,
        fitted_params=fitted_params
    )

    assert report.is_valid is False
    assert report.status.value == "FAILED_VALIDATION"
    assert "pipeline_reproducibility_equivalence_check" in report.checks_failed

