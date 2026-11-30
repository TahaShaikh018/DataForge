import pytest
import pandas as pd
from backend.prep.validation_gate import execute_final_validation_gate
from backend.prep.models import ReadinessStatus, PreparationWarning

def test_validation_gate_ready():
    df_dict = {"train": pd.DataFrame({"a": [1, 2]})}
    rep = execute_final_validation_gate(df_dict, mode="ANALYTICS_READY")
    assert rep.status == ReadinessStatus.READY
    assert rep.is_valid is True

def test_validation_gate_warnings():
    df_dict = {"train": pd.DataFrame({"a": [1, 2]})}
    w = [PreparationWarning(
        warning_id="w1", category="SMALL_SAMPLE", severity="HIGH",
        message="small N", affected_columns=[], evidence={}, recommendation="add data"
    )]
    rep = execute_final_validation_gate(df_dict, mode="ANALYTICS_READY", warnings=w)
    assert rep.status == ReadinessStatus.READY_WITH_WARNINGS
    assert rep.is_valid is True

def test_validation_gate_blocked_on_leakage():
    df_dict = {"train": pd.DataFrame({"a": [1, 2]})}
    rep = execute_final_validation_gate(df_dict, mode="ML_TRAINING", leakage_blocked=True)
    assert rep.status == ReadinessStatus.BLOCKED
    assert rep.is_valid is False

def test_validation_gate_failed_validation():
    df_dict = {"train": pd.DataFrame({"a": [1, 2]})}
    rep = execute_final_validation_gate(df_dict, mode="ML_TESTING", schema_incompatible=True)
    assert rep.status == ReadinessStatus.FAILED_VALIDATION
    assert rep.is_valid is False

# 1. Test artifact containing transformed features + target -> PASS
def test_ml_testing_features_plus_target_passes():
    df_dict = {"test": pd.DataFrame({"f1": [1.0, 2.0], "f2": [0.5, 1.5], "price": [100.0, 200.0]})}
    manifest_data = {
        "preparation_mode": "ML_TESTING",
        "pipeline_id": "pipe_123",
        "target_column": "price",
        "transformed_feature_columns": ["f1", "f2"]
    }
    rep = execute_final_validation_gate(df_dict, mode="ML_TESTING", target_column="price", manifest_data=manifest_data)
    assert "test_schema_manifest_check" in rep.checks_passed
    assert rep.is_valid is True

# 2. Test artifact missing target -> FAIL
def test_ml_testing_missing_target_fails():
    df_dict = {"test": pd.DataFrame({"f1": [1.0, 2.0], "f2": [0.5, 1.5]})}
    manifest_data = {
        "preparation_mode": "ML_TESTING",
        "pipeline_id": "pipe_123",
        "target_column": "price",
        "transformed_feature_columns": ["f1", "f2"]
    }
    rep = execute_final_validation_gate(df_dict, mode="ML_TESTING", target_column="price", manifest_data=manifest_data)
    assert "test_schema_manifest_check" in rep.checks_failed
    assert rep.is_valid is False
    assert any("target_present: False" in r for r in rep.failure_reasons)

# 3. Target accidentally included in X_test feature matrix -> FAIL
def test_ml_testing_target_in_features_fails():
    df_dict = {"test": pd.DataFrame({"f1": [1.0, 2.0], "f2": [0.5, 1.5], "price": [100.0, 200.0]})}
    manifest_data = {
        "preparation_mode": "ML_TESTING",
        "pipeline_id": "pipe_123",
        "target_column": "price",
        "transformed_feature_columns": ["f1", "f2", "price"]
    }
    rep = execute_final_validation_gate(df_dict, mode="ML_TESTING", target_column="price", manifest_data=manifest_data)
    assert "test_schema_manifest_check" in rep.checks_failed
    assert rep.is_valid is False

# 4. Missing feature -> FAIL
def test_ml_testing_missing_feature_fails():
    df_dict = {"test": pd.DataFrame({"f1": [1.0, 2.0], "price": [100.0, 200.0]})}
    manifest_data = {
        "preparation_mode": "ML_TESTING",
        "pipeline_id": "pipe_123",
        "target_column": "price",
        "transformed_feature_columns": ["f1", "f2"]
    }
    rep = execute_final_validation_gate(df_dict, mode="ML_TESTING", target_column="price", manifest_data=manifest_data)
    assert "test_schema_manifest_check" in rep.checks_failed
    assert rep.is_valid is False
    assert any("missing_columns: ['f2']" in r for r in rep.failure_reasons)

# 5. Unexpected feature -> FAIL
def test_ml_testing_unexpected_feature_fails():
    df_dict = {"test": pd.DataFrame({"f1": [1.0, 2.0], "f2": [0.5, 1.5], "extra": [9, 9], "price": [100.0, 200.0]})}
    manifest_data = {
        "preparation_mode": "ML_TESTING",
        "pipeline_id": "pipe_123",
        "target_column": "price",
        "transformed_feature_columns": ["f1", "f2"]
    }
    rep = execute_final_validation_gate(df_dict, mode="ML_TESTING", target_column="price", manifest_data=manifest_data)
    assert "test_schema_manifest_check" in rep.checks_failed
    assert rep.is_valid is False
    assert any("unexpected_columns: ['extra']" in r for r in rep.failure_reasons)

# 6. Feature dtype mismatch -> FAIL
def test_ml_testing_feature_dtype_mismatch_fails():
    df_dict = {"test": pd.DataFrame({"f1": ["a", "b"], "price": [100.0, 200.0]})}
    manifest_data = {
        "preparation_mode": "ML_TESTING",
        "pipeline_id": "pipe_123",
        "target_column": "price",
        "transformed_feature_columns": ["f1"],
        "transformed_feature_dtypes": {"f1": "float64"}
    }
    rep = execute_final_validation_gate(df_dict, mode="ML_TESTING", target_column="price", manifest_data=manifest_data)
    assert "test_schema_manifest_check" in rep.checks_failed
    assert rep.is_valid is False

# 7. ML_INFERENCE artifact without target -> PASS under inference contract
def test_ml_inference_without_target_passes():
    df_dict = {"inference": pd.DataFrame({"f1": [1.0, 2.0], "f2": [0.5, 1.5]})}
    manifest_data = {
        "preparation_mode": "ML_INFERENCE",
        "pipeline_id": "pipe_123",
        "transformed_feature_columns": ["f1", "f2"]
    }
    rep = execute_final_validation_gate(df_dict, mode="ML_INFERENCE", manifest_data=manifest_data)
    assert "inference_schema_manifest_check" in rep.checks_passed
    assert rep.is_valid is True

# 8. Classification dataset with target -> PASS
def test_ml_testing_classification_dataset_passes():
    df_dict = {"test": pd.DataFrame({"f1": [1.0, 2.0], "f2": [0.5, 1.5], "is_churn": [0, 1]})}
    manifest_data = {
        "preparation_mode": "ML_TESTING",
        "pipeline_id": "pipe_cls",
        "target_column": "is_churn",
        "target_dtype": "int64",
        "transformed_feature_columns": ["f1", "f2"]
    }
    rep = execute_final_validation_gate(df_dict, mode="ML_TESTING", target_column="is_churn", manifest_data=manifest_data)
    assert "test_schema_manifest_check" in rep.checks_passed
    assert rep.is_valid is True

# 9. Regression dataset with target -> PASS
def test_ml_testing_regression_dataset_passes():
    df_dict = {"test": pd.DataFrame({"area": [50.0, 100.0], "rooms": [2, 4], "house_price": [250000.0, 500000.0]})}
    manifest_data = {
        "preparation_mode": "ML_TESTING",
        "pipeline_id": "pipe_reg",
        "target_column": "house_price",
        "target_dtype": "float64",
        "transformed_feature_columns": ["area", "rooms"]
    }
    rep = execute_final_validation_gate(df_dict, mode="ML_TESTING", target_column="house_price", manifest_data=manifest_data)
    assert "test_schema_manifest_check" in rep.checks_passed
    assert rep.is_valid is True
