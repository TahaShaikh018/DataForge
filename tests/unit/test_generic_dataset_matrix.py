import os
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from backend.versioning.models import DatasetVersionKind, LineageTree
from backend.versioning.manager import (
    init_version_tree, get_lineage_tree, add_dataset_version,
    reconcile_and_migrate_lineage, load_version_dataframe, compute_schema_hash
)
from backend.ml.exclusion import analyze_feature_exclusions
from backend.ml.target_analyzer import analyze_target, separate_features_and_target
from backend.ml.splitting import split_data, SplitStrategyEnum, SplitRatios
from backend.ml.artifact_manager import save_ml_prepared_artifacts
from backend.prep.packager import build_and_export_artifact_package
from backend.prep.models import ValidationReport, ReadinessStatus

def create_mock_validation_report() -> ValidationReport:
    return ValidationReport(
        status=ReadinessStatus.READY,
        is_valid=True,
        checks_passed=["target_protection_check", "leakage_gate", "schema_compatibility"],
        checks_failed=[],
        summary="Generic test validation pass",
        failure_reasons=[],
        warnings=[]
    )

def execute_generic_dataset_test(df: pd.DataFrame, target_col: str, dataset_id: str, tmp_path: Path):
    """Generic test execution validating all 21 dataset-agnostic hardening invariants."""
    n_source_rows = len(df)
    n_source_cols = len(df.columns)
    assert n_source_rows > 0
    assert n_source_cols > 0

    # 1. Initialize Version Tree (v1_raw created)
    raw_path = tmp_path / f"{dataset_id}_raw.csv"
    df.to_csv(raw_path, index=False)
    with open(raw_path, "rb") as f:
        raw_bytes = f.read()

    tree = init_version_tree(dataset_id, str(raw_path), raw_bytes, n_source_rows, n_source_cols)
    assert tree.current_version_id == "v1"
    assert tree.versions[0].version_kind == DatasetVersionKind.RAW_DATASET.value
    assert tree.versions[0].is_complete_dataset is True
    assert tree.versions[0].is_ml_artifact is False

    # 2. Add Complete Dataset Cleaning Version (v2_cleaned created)
    v2_ver = add_dataset_version(
        dataset_id,
        df,
        parent_version_id="v1",
        applied_transformation={"operation": "clean_impute_missing"},
        version_kind=DatasetVersionKind.COMPLETE_CLEANED_DATASET.value
    )
    assert v2_ver.version_id == "v2"
    assert v2_ver.is_complete_dataset is True
    assert v2_ver.is_ml_artifact is False
    assert v2_ver.rows_count == n_source_rows

    tree_updated = get_lineage_tree(dataset_id)
    assert tree_updated.current_version_id == "v2"

    # 3. Target Analysis & Separation
    target_info = analyze_target(df, target_col)
    assert target_info.target_column == target_col
    X_raw, y_raw = separate_features_and_target(df, target_col)
    assert len(X_raw) == n_source_rows
    assert len(y_raw) == n_source_rows
    assert (X_raw.index == y_raw.index).all()

    # 4. Feature Exclusion
    exclusion_rep = analyze_feature_exclusions(X_raw, user_excluded_columns=[])
    X_filtered = X_raw[exclusion_rep.retained_features].copy()
    assert len(X_filtered) == n_source_rows

    # 5. Split Data
    strat = SplitStrategyEnum.RANDOM
    ratios = SplitRatios(train=0.7, val=0.15, test=0.15)
    X_tr, X_va, X_te, y_tr, y_va, y_te, split_meta = split_data(
        X_filtered, y_raw, strategy=strat, ratios=ratios, seed=42
    )

    n_tr = len(X_tr)
    n_va = len(X_va) if X_va is not None else 0
    n_te = len(X_te)
    
    # Universal Row Conservation Invariant
    assert n_tr + n_va + n_te == n_source_rows

    train_df = pd.concat([X_tr, y_tr], axis=1)
    val_df = pd.concat([X_va, y_va], axis=1) if X_va is not None else None
    test_df = pd.concat([X_te, y_te], axis=1)

    # 6. Save ML Prepared Artifacts (Must NOT create dataset version)
    pipeline_manifest = {
        "dataset_id": dataset_id,
        "source_version_id": "v2",
        "target": {"column": target_col},
        "split_configuration": {"strategy": "random"}
    }
    artifact_res = save_ml_prepared_artifacts(
        dataset_id=dataset_id,
        parent_version_id="v2",
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        pipeline_manifest=pipeline_manifest,
        python_pipeline_code="# Standalone pipeline python script"
    )
    prep_id = artifact_res["preparation_id"]
    assert prep_id.startswith("prep_")
    assert artifact_res["new_version_id"] is None

    # Lineage Tree must STILL have current_version_id == "v2"
    tree_after_prep = get_lineage_tree(dataset_id)
    assert tree_after_prep.current_version_id == "v2"
    valid_v_ids = [v.version_id for v in tree_after_prep.versions if v.is_complete_dataset]
    assert "v3" not in valid_v_ids

    # 7. Atomic Packaging Test
    splits_dict = {"train": train_df, "test": test_df}
    if val_df is not None:
        splits_dict["val"] = val_df

    val_rep = create_mock_validation_report()
    package_res = build_and_export_artifact_package(
        dataset_id=dataset_id,
        preparation_id=prep_id,
        mode="ML_TRAINING",
        df_splits=splits_dict,
        manifest_data=pipeline_manifest,
        validation_report=val_rep
    )
    assert package_res["preparation_id"] == prep_id
    assert Path(package_res["artifact_paths"]["prepared_train"]).exists()
    assert Path(package_res["artifact_paths"]["manifest"]).exists()


# SYNTHETIC DATASETS A through O

def test_dataset_a_numeric_continuous(tmp_path):
    """Dataset A: Numeric continuous dataset (regression)."""
    np.random.seed(42)
    df = pd.DataFrame({
        "feature_1": np.random.randn(100),
        "feature_2": np.random.randn(100) * 10,
        "feature_3": np.random.uniform(0, 100, 100),
        "target_val": np.random.randn(100)
    })
    execute_generic_dataset_test(df, "target_val", "ds_syn_a", tmp_path)

def test_dataset_b_numeric_strings_with_spaces(tmp_path):
    """Dataset B: Numeric values stored as strings with blank spaces (e.g. TotalCharges)."""
    df = pd.DataFrame({
        "tenure": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 10,
        "TotalCharges": ["29.85", "1889.5", " ", "108.15", "300.0", "500.2", " ", "88.9", "120.0", "450.5"] * 10,
        "churn": ["No", "Yes", "No", "No", "Yes", "No", "Yes", "No", "No", "Yes"] * 10
    })
    execute_generic_dataset_test(df, "churn", "ds_syn_b", tmp_path)
    
    # Assert TotalCharges is retained as numeric feature
    X = df.drop(columns=["churn"])
    rep = analyze_feature_exclusions(X, user_excluded_columns=[])
    assert "TotalCharges" in rep.retained_features

def test_dataset_c_mixed_categorical(tmp_path):
    """Dataset C: Mixed binary, multiclass, identifier, numeric columns."""
    df = pd.DataFrame({
        "user_id": [f"usr_{i}" for i in range(100)],
        "gender": ["M", "F"] * 50,
        "tier": ["Gold", "Silver", "Bronze", "Platinum"] * 25,
        "age": np.random.randint(18, 70, 100),
        "clicked": [0, 1] * 50
    })
    execute_generic_dataset_test(df, "clicked", "ds_syn_c", tmp_path)

def test_dataset_d_missing_values(tmp_path):
    """Dataset D: Missing numeric and categorical values."""
    df = pd.DataFrame({
        "num_val": [1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0, 9.0, 10.0] * 5,
        "cat_val": ["A", None, "B", "C", "A", None, "B", "C", "A", "B"] * 5,
        "label": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 5
    })
    execute_generic_dataset_test(df, "label", "ds_syn_d", tmp_path)

def test_dataset_e_no_identifier(tmp_path):
    """Dataset E: Dataset with no explicit identifier column."""
    df = pd.DataFrame({
        "v1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 5,
        "v2": [10.5, 20.5, 30.5, 40.5, 50.5, 60.5, 70.5, 80.5, 90.5, 100.5] * 5,
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 5
    })
    execute_generic_dataset_test(df, "target", "ds_syn_e", tmp_path)

def test_dataset_f_datetime_columns(tmp_path):
    """Dataset F: Dataset with datetime columns."""
    dates = pd.date_range("2023-01-01", periods=50)
    df = pd.DataFrame({
        "signup_date": dates,
        "amount": np.random.exponential(100, 50),
        "target_col": [0, 1] * 25
    })
    execute_generic_dataset_test(df, "target_col", "ds_syn_f", tmp_path)

def test_dataset_g_duplicate_looking_unique_rows(tmp_path):
    """Dataset G: Similar looking feature values with unique row identities."""
    df = pd.DataFrame({
        "a": [1, 1, 1, 1, 1] * 10,
        "b": [2, 2, 2, 2, 2] * 10,
        "target": [0, 1, 0, 1, 0] * 10
    })
    execute_generic_dataset_test(df, "target", "ds_syn_g", tmp_path)

def test_dataset_h_exact_duplicate_rows(tmp_path):
    """Dataset H: Dataset with exact duplicate rows."""
    df = pd.DataFrame({
        "x": [10, 20, 10, 20, 30, 40, 50, 60, 70, 80] * 5,
        "y": [1.5, 2.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5] * 5,
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 5
    })
    execute_generic_dataset_test(df, "target", "ds_syn_h", tmp_path)

def test_dataset_i_imbalanced_classification(tmp_path):
    """Dataset I: Highly imbalanced binary classification target."""
    target = [0] * 90 + [1] * 10
    df = pd.DataFrame({
        "feat_1": np.random.randn(100),
        "feat_2": np.random.randn(100),
        "target": target
    })
    execute_generic_dataset_test(df, "target", "ds_syn_i", tmp_path)

def test_dataset_j_multiclass_target(tmp_path):
    """Dataset J: Multiclass classification target."""
    df = pd.DataFrame({
        "f1": np.random.randn(60),
        "f2": np.random.randn(60),
        "class_label": ["Red", "Green", "Blue"] * 20
    })
    execute_generic_dataset_test(df, "class_label", "ds_syn_j", tmp_path)

def test_dataset_k_small_dataset(tmp_path):
    """Dataset K: Small dataset for train/val/test splitting."""
    df = pd.DataFrame({
        "a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    execute_generic_dataset_test(df, "target", "ds_syn_k", tmp_path)

def test_dataset_l_constant_columns(tmp_path):
    """Dataset L: Dataset containing constant columns."""
    df = pd.DataFrame({
        "constant_col": ["SAME"] * 50,
        "useful_col": np.random.randn(50),
        "target": [0, 1] * 25
    })
    execute_generic_dataset_test(df, "target", "ds_syn_l", tmp_path)

def test_dataset_m_indicator_columns(tmp_path):
    """Dataset M: Dataset with one-hot / indicator columns."""
    df = pd.DataFrame({
        "is_active": [1, 0] * 30,
        "has_discount": [0, 1] * 30,
        "score": np.random.uniform(50, 100, 60),
        "target": [0, 1] * 30
    })
    execute_generic_dataset_test(df, "target", "ds_syn_m", tmp_path)

def test_dataset_n_unusual_column_names(tmp_path):
    """Dataset N: Dataset with unusual column names (special characters, spaces)."""
    df = pd.DataFrame({
        "First Name & Middle Name!": ["Alice", "Bob"] * 25,
        "Total Revenue ($)": [100.5, 200.0] * 25,
        "User Status?": [1, 0] * 25
    })
    execute_generic_dataset_test(df, "User Status?", "ds_syn_n", tmp_path)

def test_dataset_o_mixed_numeric_categorical_similar_values(tmp_path):
    """Dataset O: Numeric and categorical columns sharing similar values."""
    df = pd.DataFrame({
        "code_num": [100, 200, 300, 400, 500] * 10,
        "code_str": ["100", "200", "300", "400", "500"] * 10,
        "target": [0, 1, 0, 1, 0] * 10
    })
    execute_generic_dataset_test(df, "target", "ds_syn_o", tmp_path)

def test_legacy_corrupted_version_reconciliation():
    """Verifies reconciliation routine flags legacy corrupted preparation versions as INVALID_ARTIFACT_VERSION."""
    v1 = {
        "version_id": "v1",
        "version_name": "raw_v1",
        "version_kind": "RAW_DATASET",
        "is_complete_dataset": True,
        "is_ml_artifact": False,
        "file_path": "path/v1.csv",
        "file_hash": "hash1",
        "rows_count": 7043,
        "columns_count": 21,
        "status": "VALID"
    }
    v2 = {
        "version_id": "v2",
        "version_name": "cleaned_v2",
        "version_kind": "COMPLETE_CLEANED_DATASET",
        "is_complete_dataset": True,
        "is_ml_artifact": False,
        "file_path": "path/v2.parquet",
        "file_hash": "hash2",
        "rows_count": 7043,
        "columns_count": 21,
        "status": "VALID"
    }
    v3_corrupted = {
        "version_id": "v3",
        "version_name": "cleaned_v3",
        "version_kind": "COMPLETE_CLEANED_DATASET",
        "is_complete_dataset": True,
        "is_ml_artifact": False,
        "file_path": "path/v3.parquet",
        "file_hash": "hash3",
        "rows_count": 4930,
        "columns_count": 19,
        "status": "VALID",
        "applied_transformation": {"operation": "dataset_preparation"}
    }

    tree = LineageTree(
        dataset_id="ds_test_recon",
        current_version_id="v3",
        versions=[v1, v2, v3_corrupted]
    )

    reconcile_and_migrate_lineage(tree)

    assert tree.current_version_id == "v2"
    v3_obj = next(v for v in tree.versions if v.version_id == "v3")
    assert v3_obj.status == "INVALID_ARTIFACT_VERSION"
    assert v3_obj.is_complete_dataset is False
    assert v3_obj.is_ml_artifact is True

def test_eda_version_resolution_regression(tmp_path):
    """
    Regression Test (Requirement 7):
    Given:
    v1 = 7043x21 RAW_DATASET (complete)
    v2 = 7043x21 COMPLETE_CLEANED_DATASET (complete)
    v3 = 4930x19 ML-preparation output
    v4 = 3451x46 transformed train output

    EDA must resolve v2, never v3 or v4.
    Requesting v3 or v4 directly must raise a ValueError.
    """
    from backend.versioning.manager import resolve_complete_dataset_version, save_lineage_tree
    
    dataset_id = "ds_eda_regression_test"
    v1 = {
        "version_id": "v1",
        "version_name": "raw_v1",
        "version_kind": "RAW_DATASET",
        "is_complete_dataset": True,
        "is_ml_artifact": False,
        "file_path": str(tmp_path / "v1.csv"),
        "file_hash": "hash1",
        "rows_count": 7043,
        "columns_count": 21,
        "status": "VALID"
    }
    v2 = {
        "version_id": "v2",
        "version_name": "cleaned_v2",
        "version_kind": "COMPLETE_CLEANED_DATASET",
        "is_complete_dataset": True,
        "is_ml_artifact": False,
        "file_path": str(tmp_path / "v2.parquet"),
        "file_hash": "hash2",
        "rows_count": 7043,
        "columns_count": 21,
        "status": "VALID"
    }
    v3_ml_prep = {
        "version_id": "v3",
        "version_name": "prep_v3",
        "version_kind": "TRAIN_SPLIT",
        "is_complete_dataset": False,
        "is_ml_artifact": True,
        "file_path": str(tmp_path / "v3.parquet"),
        "file_hash": "hash3",
        "rows_count": 4930,
        "columns_count": 19,
        "status": "VALID",
        "applied_transformation": {"operation": "ml_preparation"}
    }
    v4_transformed_train = {
        "version_id": "v4",
        "version_name": "transformed_v4",
        "version_kind": "TRANSFORMED_TRAIN_MATRIX",
        "is_complete_dataset": False,
        "is_ml_artifact": True,
        "file_path": str(tmp_path / "v4.parquet"),
        "file_hash": "hash4",
        "rows_count": 3451,
        "columns_count": 46,
        "status": "VALID",
        "applied_transformation": {"operation": "dataset_preparation"}
    }

    tree = LineageTree(
        dataset_id=dataset_id,
        current_version_id="v2",
        versions=[v1, v2, v3_ml_prep, v4_transformed_train]
    )
    save_lineage_tree(tree)

    # 1. Default resolution (no version specified) MUST resolve v2
    resolved_ver = resolve_complete_dataset_version(dataset_id, version_id=None)
    assert resolved_ver.version_id == "v2"
    assert resolved_ver.rows_count == 7043
    assert resolved_ver.columns_count == 21
    assert resolved_ver.is_complete_dataset is True
    assert resolved_ver.is_ml_artifact is False

    # 2. Requesting v3 explicitly MUST fail
    with pytest.raises(ValueError, match="v3"):
        resolve_complete_dataset_version(dataset_id, version_id="v3")

    # 3. Requesting v4 explicitly MUST fail
    with pytest.raises(ValueError, match="v4"):
        resolve_complete_dataset_version(dataset_id, version_id="v4")

    # 4. Requesting v2 explicitly MUST succeed
    v2_resolved = resolve_complete_dataset_version(dataset_id, version_id="v2")
    assert v2_resolved.version_id == "v2"

