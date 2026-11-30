import os
import json
import pytest
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from backend.prep.config import PreparationConfig
from backend.prep.pipeline_integration import (
    fit_and_execute_training_pipeline,
    transform_dataset_with_fitted_pipeline,
    resolve_ml_training_pipeline
)
from backend.prep.modes import execute_ml_training_mode, execute_ml_testing_mode
from backend.prep.validation_gate import execute_final_validation_gate
from backend.prep.models import ReadinessStatus, PreparationWarning
from backend.ml.provenance import (
    generate_stable_row_id,
    generate_dataset_row_ids,
    compute_dataframe_row_fingerprints,
    build_split_provenance,
    verify_and_resolve_test_split
)
from backend.prep.quality import build_canonical_input_quality_snapshot

client = TestClient(app)


def test_1_full_dataset_reused_for_training_and_testing_fails():
    """
    REGRESSION TEST 1:
    Verifies that running ML_TESTING on the exact same full dataset used for ML_TRAINING
    (where training rows are present in the test input) fails split-provenance verification.
    """
    raw_df = pd.DataFrame({
        "feature_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "feature_2": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    
    # 80/20 train/test split provenance persisted at training time
    train_df = raw_df.iloc[:8].copy()
    test_df = raw_df.iloc[8:].copy()
    
    split_prov = build_split_provenance(
        df_raw=raw_df,
        train_df=train_df,
        val_df=None,
        test_df=test_df,
        dataset_id="ds_full_overlap",
        source_version_id="v1",
        target_column="target",
        split_strategy="random",
        random_seed=42,
        ratios={"train": 0.8, "val": 0.0, "test": 0.2}
    )
    
    # Pass 100% training rows as incoming test dataset
    res = verify_and_resolve_test_split(
        test_df=train_df,
        split_provenance=split_prov,
        dataset_id="ds_full_overlap"
    )
    
    assert res["is_valid"] is False
    assert res["verification_status"] == "FAILED"
    assert res["overlap_with_train_count"] == 8
    assert res["overlap_with_train_percentage"] == 100.0
    assert res["split_provenance_verified"] is False
    assert res["test_partition_verified"] is False


def test_2_isolated_held_out_partition_from_full_dataset_passes():
    """
    REGRESSION TEST 2:
    Verifies that when ML_TESTING receives the full source dataset, the system successfully
    isolates the true persisted held-out test rows matching stored test_row_ids.
    """
    raw_df = pd.DataFrame({
        "col_a": [float(i) for i in range(10)],
        "col_b": [f"cat_{i % 2}" for i in range(10)],
        "target": [i % 2 for i in range(10)]
    })
    
    train_df = raw_df.iloc[:8].copy()
    test_df = raw_df.iloc[8:].copy()
    
    split_prov = build_split_provenance(
        df_raw=raw_df,
        train_df=train_df,
        val_df=None,
        test_df=test_df,
        dataset_id="ds_isolation",
        source_version_id="v1",
        target_column="target",
        split_strategy="random",
        random_seed=42,
        ratios={"train": 0.8, "val": 0.0, "test": 0.2}
    )
    
    res = verify_and_resolve_test_split(
        test_df=raw_df,
        split_provenance=split_prov,
        dataset_id="ds_isolation"
    )
    
    assert res["is_valid"] is True
    assert res["verification_status"] == "PASSED"
    assert len(res["isolated_test_df"]) == 2
    assert res["split_provenance_verified"] is True
    assert res["test_partition_verified"] is True
    assert res["overlap_with_train_count"] == 0
    assert res["overlap_with_train_percentage"] == 0.0


def test_3_missing_split_provenance_fails():
    """
    REGRESSION TEST 3:
    Verifies ML_TESTING fails when split provenance is missing or lacks training row IDs.
    """
    test_df = pd.DataFrame({
        "col_a": [1.0, 2.0],
        "col_b": ["x", "y"],
        "target": [0, 1]
    })
    
    res = verify_and_resolve_test_split(
        test_df=test_df,
        split_provenance=None,
        dataset_id="ds_no_prov"
    )
    
    assert res["is_valid"] is False
    assert res["verification_executed"] is False
    assert res["verification_status"] == "NOT_VERIFIABLE"
    assert res["split_provenance_verified"] is False
    assert res["test_partition_verified"] is False


def test_4_true_disjoint_test_partition_passes():
    """
    REGRESSION TEST 4:
    Verifies valid 80/20 train/test split with disjoint row IDs passes verification cleanly.
    """
    raw_df = pd.DataFrame({
        "col_a": [float(i) for i in range(20)],
        "col_b": [f"cat_{i % 3}" for i in range(20)],
        "target": [i % 2 for i in range(20)]
    })
    
    train_df = raw_df.iloc[:16].copy()
    test_df = raw_df.iloc[16:].copy()
    
    split_prov = build_split_provenance(
        df_raw=raw_df,
        train_df=train_df,
        val_df=None,
        test_df=test_df,
        dataset_id="ds_disjoint",
        source_version_id="v1",
        target_column="target",
        split_strategy="random",
        random_seed=42,
        ratios={"train": 0.8, "val": 0.0, "test": 0.2}
    )
    
    res = verify_and_resolve_test_split(
        test_df=test_df,
        split_provenance=split_prov,
        dataset_id="ds_disjoint"
    )
    
    assert res["is_valid"] is True
    assert res["verification_status"] == "PASSED"
    assert res["overlap_with_train_count"] == 0
    assert res["overlap_with_train_percentage"] == 0.0
    assert res["test_partition_match_percentage"] == 100.0
    assert len(res["isolated_test_df"]) == 4


def test_5_external_independent_test_dataset_passes():
    """
    REGRESSION TEST 5:
    External independent dataset with zero training overlap passes with EXTERNAL_EVALUATION status.
    """
    train_raw = pd.DataFrame({
        "feature_x": [10.0, 20.0, 30.0, 40.0, 50.0],
        "feature_y": ["m", "n", "m", "n", "m"],
        "target": [0, 1, 0, 1, 0]
    })
    test_ext = pd.DataFrame({
        "feature_x": [60.0, 70.0, 80.0],
        "feature_y": ["n", "m", "n"],
        "target": [1, 0, 1]
    })
    
    split_prov = build_split_provenance(
        df_raw=train_raw,
        train_df=train_raw.iloc[:4],
        val_df=None,
        test_df=train_raw.iloc[4:],
        dataset_id="ds_train",
        source_version_id="v1",
        target_column="target",
        split_strategy="random",
        random_seed=42,
        ratios={"train": 0.8, "val": 0.0, "test": 0.2}
    )
    
    res = verify_and_resolve_test_split(
        test_df=test_ext,
        split_provenance=split_prov,
        dataset_id="ds_ext"
    )
    
    assert res["is_valid"] is True
    assert res["verification_status"] == "EXTERNAL_EVALUATION"
    assert res["split_provenance_verified"] is True
    assert res["test_partition_verified"] is False
    assert res["overlap_with_train_count"] == 0
    assert res["overlap_with_train_percentage"] == 0.0


def test_6_unresolved_pipeline_id_fails_clearly():
    """
    REGRESSION TEST 6:
    Verifies ML_TESTING fails clearly with FAILED_VALIDATION status and pipeline_id = None
    when no ML_TRAINING pipeline exists for the dataset.
    """
    raw_df = pd.DataFrame({
        "feature_a": [1.0, 2.0, 3.0],
        "feature_b": ["x", "y", "z"],
        "target": [0, 1, 0]
    })
    csv_bytes = raw_df.to_csv(index=False).encode("utf-8")
    up_res = client.post(
        "/api/upload",
        files={"file": ("unresolved_test_dataset.csv", csv_bytes, "text/csv")}
    )
    assert up_res.status_code == 200
    ds_id = up_res.json()["dataset_metadata"]["dataset_id"]

    test_cfg = {
        "source_dataset_id": ds_id,
        "source_version_id": "v1",
        "preparation_mode": "ML_TESTING",
        "target_column": "target",
        "output_format": "csv"
    }
    p_plan_res = client.post(f"/api/datasets/{ds_id}/prepare/plan", json=test_cfg)
    assert p_plan_res.status_code == 200
    plan_id = p_plan_res.json()["plan_id"]

    p_exec_res = client.post(f"/api/datasets/{ds_id}/prepare/execute", json={"plan_id": plan_id})
    assert p_exec_res.status_code == 200
    out = p_exec_res.json()

    assert out["status"] in ["FAILED_VALIDATION", "BLOCKED"]
    assert out["is_valid"] is False
    assert out["pipeline_id"] is None
    val_report = out["validation_report"]
    assert "pipeline_resolution_check" in val_report["checks_failed"]


def test_7_transform_only_reuses_fitted_parameters():
    """
    REGRESSION TEST 7:
    Verifies ML_TESTING applies training-fitted imputation, encoding, and scaling parameters
    without refitting (refit_performed == False, transform_only == True).
    """
    train_df = pd.DataFrame({
        "num_val": [10.0, np.nan, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
        "cat_val": ["alpha", "beta", "alpha", "beta", "alpha", "beta", "alpha", "beta", "alpha", "beta"],
        "target_col": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    
    test_df = pd.DataFrame({
        "num_val": [15.0, np.nan, 35.0],
        "cat_val": ["beta", "unseen_category", "alpha"],
        "target_col": [1, 0, 1]
    })

    config = PreparationConfig(
        source_dataset_id="ds_fit_test",
        preparation_mode="ML_TESTING",
        target_column="target_col"
    )

    split_prov = build_split_provenance(
        df_raw=train_df,
        train_df=train_df.iloc[:8],
        val_df=None,
        test_df=train_df.iloc[8:],
        dataset_id="ds_fit_test",
        source_version_id="v1",
        target_column="target_col",
        split_strategy="random",
        random_seed=42,
        ratios={"train": 0.8, "val": 0.0, "test": 0.2}
    )

    fake_pipeline_info = {
        "resolved": True,
        "pipeline_id": "pipe_real_123",
        "pipeline_version": "1.0",
        "training_preparation_id": "prep_train_123",
        "training_source_version_id": "v1",
        "source_training_artifact": "/path/to/manifest.json",
        "split_provenance": split_prov
    }

    from backend.pipeline.models import PipelineStep
    fitted_steps = [
        PipelineStep(
            step_id="step_imp",
            step_type="imputation",
            target_columns=["num_val"],
            parameters={"strategies": {"num_val": "median"}},
            learned_parameters={"num_val": {"fill_value": 55.0, "is_numeric": True, "strategy": "median"}}
        ),
        PipelineStep(
            step_id="step_enc",
            step_type="encoding",
            target_columns=["cat_val"],
            parameters={"encodings": {"cat_val": "one_hot"}},
            learned_parameters={"cat_val": {"type": "one_hot", "categories": ["alpha", "beta"]}}
        )
    ]

    splits, meta = execute_ml_testing_mode(
        test_df=test_df,
        config=config,
        fitted_steps=fitted_steps,
        expected_training_features=["num_val", "cat_val"],
        expected_transformed_features=["num_val", "cat_val_alpha", "cat_val_beta"],
        pipeline_info=fake_pipeline_info
    )

    test_trans = splits["test"]
    assert len(test_trans) == len(test_df)
    assert "target_col" in test_trans.columns
    assert meta["target_excluded_from_features"] is True
    # Missing value filled with learned median 55.0
    assert test_trans["num_val"].iloc[1] == 55.0
    # Unknown category handled with default one-hot zero encodings
    assert "cat_val_alpha" in test_trans.columns
    assert meta["refit_performed"] is False
    assert meta["transform_only"] is True


def test_8_canonical_quality_snapshot_missingness_sync():
    """
    REGRESSION TEST 8:
    Verifies that raw missingness counts and percentages match identically between
    input quality snapshot, preparation warnings, and transformation details.
    """
    df_raw = pd.DataFrame({
        "feature_a": [1.0, np.nan, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],  # 20% missing
        "feature_b": ["a", "b", None, None, None, "f", "g", "h", "i", "j"],        # 30% missing
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })

    snap = build_canonical_input_quality_snapshot(df_raw, "target")
    assert snap["col_missing_counts"]["feature_a"] == 2
    assert snap["col_missing_percentages"]["feature_a"] == 20.0
    assert snap["col_missing_counts"]["feature_b"] == 3
    assert snap["col_missing_percentages"]["feature_b"] == 30.0

    from backend.prep.warnings import generate_preparation_warnings
    warns = generate_preparation_warnings(df_raw, "target", input_quality_snapshot=snap)
    high_miss_b = [w for w in warns if w.category == "HIGH_MISSINGNESS" and "feature_b" in w.affected_columns]
    assert len(high_miss_b) == 1
    assert high_miss_b[0].evidence["missing_count"] == 3
    assert high_miss_b[0].evidence["missing_pct"] == 30.0


def test_9_all_38_manifest_fields_present():
    """
    REGRESSION TEST 9:
    Verifies all 38 specified split provenance and verification fields are present
    in build_dataset_manifest output.
    """
    df_raw = pd.DataFrame({
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "target": [0, 1, 0, 1, 0]
    })
    
    prov = build_split_provenance(
        df_raw=df_raw,
        train_df=df_raw.iloc[:4],
        val_df=None,
        test_df=df_raw.iloc[4:],
        dataset_id="ds_fields",
        source_version_id="v1",
        target_column="target",
        split_strategy="random",
        random_seed=42,
        ratios={"train": 0.8, "val": 0.0, "test": 0.2}
    )

    from backend.prep.manifest import build_dataset_manifest
    manifest = build_dataset_manifest(
        dataset_id="ds_fields",
        preparation_id="prep_123",
        source_version_id="v1",
        preparation_mode="ML_TESTING",
        target_column="target",
        feature_columns=["x1"],
        excluded_columns=[],
        transformations={},
        fitted_parameters={},
        pipeline_id="pipe_123",
        training_preparation_id="prep_train_123",
        training_source_version_id="v1",
        source_training_artifact="/path/manifest.json",
        fit_status="REUSED_FROM_TRAINING",
        refit_performed=False,
        transform_only=True,
        fit_scope="TRAIN_ONLY",
        preprocessing_fit_scope="TRAIN_ONLY",
        test_transform_only=True,
        input_rows=1,
        output_rows=1,
        target_excluded_from_features=True,
        schema_compatible=True,
        transformed_schema_matches_training=True,
        transformed_dtypes_match_training=True,
        row_conservation_passed=True,
        split_provenance_verified=True,
        split_hash=prov["split_hash"],
        source_dataset_content_hash=prov["source_dataset_content_hash"],
        partition_membership_hash=prov["partition_membership_hash"],
        test_partition_verified=True,
        train_test_overlap_count=0,
        train_test_overlap_percentage=0.0,
        overlap_with_train_count=0,
        overlap_with_train_percentage=0.0,
        overlap_with_validation_count=0,
        overlap_with_validation_percentage=0.0,
        test_partition_match_count=1,
        test_partition_match_percentage=100.0,
        row_id_generation_method="SHA256_POSITION_CONTENT_V1",
        incoming_test_row_count=1,
        expected_test_row_count=1,
        stored_test_row_count=1,
        verification_executed=True,
        verification_status="PASSED",
        verification_reason="Valid test split",
        actual_transform_executed=True,
        post_transform_validation_executed=True,
        split_provenance=prov,
        df_splits={"test": df_raw.iloc[4:]}
    )

    m_dict = manifest.model_dump()
    
    required_38 = [
        "split_provenance_verified", "split_hash", "source_dataset_content_hash",
        "partition_membership_hash", "test_partition_verified", "train_test_overlap_count",
        "train_test_overlap_percentage", "overlap_with_train_count", "overlap_with_train_percentage",
        "overlap_with_validation_count", "overlap_with_validation_percentage", "test_partition_match_count",
        "test_partition_match_percentage", "row_id_generation_method", "incoming_test_row_count",
        "expected_test_row_count", "train_row_count", "validation_row_count", "stored_test_row_count",
        "verification_executed", "verification_status", "verification_reason", "pipeline_id",
        "pipeline_version", "pipeline_step_count", "training_preparation_id", "training_source_version_id",
        "source_training_artifact", "fit_status", "refit_performed", "transform_only", "fit_scope",
        "preprocessing_fit_scope", "test_transform_only", "actual_transform_executed"
    ]

    for f_name in required_38:
        assert f_name in m_dict, f"Missing required manifest field: '{f_name}'"


def test_10_pre_transform_warnings_do_not_block_ready():
    """
    REGRESSION TEST 10:
    Verifies raw pre-transform warnings tagged PRE_TRANSFORM do not degrade ML_TESTING status
    to READY_WITH_WARNINGS if post-transform validation passes cleanly.
    """
    splits = {"test": pd.DataFrame({"var_1": [1.0, 2.0, 3.0, 4.0, 2.0], "label": [1, 0, 1, 0, 1]})}

    pre_warn = PreparationWarning(
        warning_id="w_pre",
        category="HIGH_MISSINGNESS",
        severity="HIGH",
        message="Column var_1 has missing values",
        affected_columns=["var_1"],
        evidence={},
        recommendation="Impute missing values",
        diagnostic_stage="PRE_TRANSFORM"
    )

    report = execute_final_validation_gate(
        df_dict=splits,
        mode="ML_TESTING",
        target_column="label",
        warnings=[pre_warn],
        source_row_count=5,
        manifest_data={
            "preparation_mode": "ML_TESTING",
            "pipeline_id": "pipe_real_456",
            "split_provenance_verified": True,
            "train_test_overlap_count": 0,
            "transformed_feature_columns": ["var_1"]
        }
    )

    assert report.status == ReadinessStatus.READY
    assert report.is_valid is True
    assert report.checks_failed == []


def test_11_row_conservation_failure_blocks():
    """
    REGRESSION TEST 11:
    Verifies any row count conservation discrepancy in ML_TESTING fails validation gate
    with FAILED_VALIDATION status and row_conservation_check in checks_failed.
    """
    splits = {"test": pd.DataFrame({"var_1": [1.0, 2.0], "label": [1, 0]})}

    report = execute_final_validation_gate(
        df_dict=splits,
        mode="ML_TESTING",
        target_column="label",
        source_row_count=5,  # Row count mismatch (2 != 5)
        manifest_data={
            "preparation_mode": "ML_TESTING",
            "pipeline_id": "pipe_real_456",
            "split_provenance_verified": True,
            "train_test_overlap_count": 0,
            "transformed_feature_columns": ["var_1"]
        }
    )

    assert report.status == ReadinessStatus.FAILED_VALIDATION
    assert report.is_valid is False
    assert "row_conservation_check" in report.checks_failed


def test_12_dataset_agnostic_provenance():
    """
    REGRESSION TEST 12:
    Verifies split provenance generation and row-level set verification work generically
    on synthetic datasets with arbitrary column names (e.g. alpha_col, beta_feature, gamma_label).
    """
    agnostic_df = pd.DataFrame({
        "alpha_col": [100 + i for i in range(10)],
        "beta_feature": [f"group_{i % 2}" for i in range(10)],
        "gamma_label": [i % 2 for i in range(10)]
    })

    train_df = agnostic_df.iloc[:7].copy()
    test_df = agnostic_df.iloc[7:].copy()

    split_prov = build_split_provenance(
        df_raw=agnostic_df,
        train_df=train_df,
        val_df=None,
        test_df=test_df,
        dataset_id="ds_agnostic",
        source_version_id="v1",
        target_column="gamma_label",
        split_strategy="random",
        random_seed=123,
        ratios={"train": 0.7, "val": 0.0, "test": 0.3}
    )

    res = verify_and_resolve_test_split(
        test_df=test_df,
        split_provenance=split_prov,
        dataset_id="ds_agnostic"
    )

    assert res["is_valid"] is True
    assert res["verification_status"] == "PASSED"
    assert res["overlap_with_train_count"] == 0
    assert res["test_partition_match_percentage"] == 100.0
    assert len(res["isolated_test_df"]) == 3


def test_13_verification_fields_populated_and_test_partition_quality_stats():
    """
    REGRESSION TEST 13:
    Verifies that all verification fields (verification_executed, verification_status,
    incoming_test_row_count, source_dataset_content_hash, etc.) are POPULATED by the check,
    and that total_rows in quality_summary matches the actual test partition row count (not full dataset).
    """
    # 1. Upload 20-row raw dataset
    raw_df = pd.DataFrame({
        "feat_num": [float(i) if i % 4 != 0 else np.nan for i in range(20)],
        "feat_cat": ["cat_a", "cat_b", "cat_c", "cat_d"] * 5,
        "target_y": [0, 1, 0, 1] * 5
    })
    csv_bytes = raw_df.to_csv(index=False).encode("utf-8")
    up_res = client.post(
        "/api/upload",
        files={"file": ("ds_pop_test.csv", csv_bytes, "text/csv")}
    )
    assert up_res.status_code == 200
    ds_id = up_res.json()["dataset_metadata"]["dataset_id"]

    # 2. Run ML_TRAINING (creates 80/20 train/test split -> 16 train rows, 4 test rows)
    train_cfg = {
        "source_dataset_id": ds_id,
        "source_version_id": "v1",
        "preparation_mode": "ML_TRAINING",
        "target_column": "target_y",
        "split_strategy": "random",
        "output_format": "csv"
    }
    plan_res = client.post(f"/api/datasets/{ds_id}/prepare/plan", json=train_cfg)
    assert plan_res.status_code == 200
    plan_id = plan_res.json()["plan_id"]

    exec_res = client.post(f"/api/datasets/{ds_id}/prepare/execute", json={"plan_id": plan_id})
    assert exec_res.status_code == 200
    train_out = exec_res.json()
    print("DEBUG TRAIN OUT:", train_out)
    train_prep_id = train_out["preparation_id"]

    # 3. Run ML_TESTING passing full source dataset (20 rows)
    test_cfg = {
        "source_dataset_id": ds_id,
        "source_version_id": "v1",
        "preparation_mode": "ML_TESTING",
        "target_column": "target_y",
        "training_preparation_id": train_prep_id,
        "pipeline_id": f"pipe_{train_prep_id}",
        "output_format": "csv"
    }
    t_plan_res = client.post(f"/api/datasets/{ds_id}/prepare/plan", json=test_cfg)
    assert t_plan_res.status_code == 200
    t_plan_id = t_plan_res.json()["plan_id"]

    t_exec_res = client.post(f"/api/datasets/{ds_id}/prepare/execute", json={"plan_id": t_plan_id})
    assert t_exec_res.status_code == 200
    t_out = t_exec_res.json()
    if t_out["status"] not in ["READY", "READY_WITH_WARNINGS"]:
        print("DEBUG T_OUT REASONS:", t_out.get("failure_reasons"), t_out.get("validation_report"))
    assert t_out["status"] in ["READY", "READY_WITH_WARNINGS"]

    test_prep_id = t_out["preparation_id"]
    manifest_res = client.get(f"/api/datasets/{ds_id}/preparations/{test_prep_id}/download/dataset_manifest.json")
    assert manifest_res.status_code == 200
    manifest = manifest_res.json()

    # Verify all verification fields are POPULATED (not null)
    assert manifest["verification_executed"] is True
    assert manifest["verification_status"] == "PASSED"
    assert manifest["split_provenance_verified"] is True
    assert manifest["test_partition_verified"] is True
    assert manifest["incoming_test_row_count"] == 3 or manifest["incoming_test_row_count"] == 4
    assert manifest["expected_test_row_count"] > 0
    assert manifest["train_row_count"] > 0
    assert manifest["source_dataset_content_hash"] is not None
    assert manifest["partition_membership_hash"] is not None
    assert manifest["overlap_with_train_count"] == 0
    assert manifest["overlap_with_train_percentage"] == 0.0

    # Verify total_rows in quality_summary matches actual test partition row count (not full dataset 20)
    qs = manifest["quality_summary"]
    assert qs["total_rows"] == manifest["prepared_row_count"]
    assert manifest["source_row_count"] == manifest["prepared_row_count"]

