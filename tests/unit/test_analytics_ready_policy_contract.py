import pytest
import pandas as pd
import numpy as np
import json
from pathlib import Path

from backend.prep.config import PreparationConfig
from backend.prep.models import ReadinessStatus, PreparationWarning
from backend.prep.modes import execute_analytics_ready_mode
from backend.prep.validation_gate import execute_final_validation_gate
from backend.prep.manifest import build_dataset_manifest
from backend.prep.packager import build_and_export_artifact_package

def test_fix1_numeric_coercion_above_threshold():
    """FIX 1: String object column with 96% numeric strings must be converted to numeric dtype."""
    # 96 numeric values out of 100 non-null values (coercion rate = 96% >= 95%)
    data = [f"{(i * 1.5):.2f}" for i in range(96)] + ["N/A", "invalid", "foo", "bar"]
    df = pd.DataFrame({"usr_id": [f"u_{i}" for i in range(100)], "total_revenue_str": data})

    cfg = PreparationConfig(source_dataset_id="ds_coercion_pass", preparation_mode="ANALYTICS_READY", feature_columns=["total_revenue_str"])
    splits_dict, meta = execute_analytics_ready_mode(df, cfg)

    df_prep = splits_dict["prepared_dataset"]
    assert pd.api.types.is_numeric_dtype(df_prep["total_revenue_str"])
    assert meta["total_missing_cells"] == 0

    # Verify manifest recorded dtype correction event
    dtype_events = meta.get("dtype_correction_events", [])
    assert len(dtype_events) == 1
    assert dtype_events[0]["column"] == "total_revenue_str"
    assert dtype_events[0]["coercion_success_rate"] >= 0.95


def test_fix1_numeric_coercion_below_threshold():
    """FIX 1: String object column with 80% numeric strings must remain object/categorical dtype."""
    # 80 numeric values out of 100 non-null values (coercion rate = 80% < 95%)
    data = [f"{i}" for i in range(80)] + ["cat"] * 20
    df = pd.DataFrame({"usr_id": [f"u_{i}" for i in range(100)], "mixed_code": data})

    cfg = PreparationConfig(source_dataset_id="ds_coercion_fail", preparation_mode="ANALYTICS_READY", feature_columns=["mixed_code"])
    splits_dict, meta = execute_analytics_ready_mode(df, cfg)

    df_prep = splits_dict["prepared_dataset"]
    assert not pd.api.types.is_numeric_dtype(df_prep["mixed_code"])
    assert meta["total_missing_cells"] == 0

    dtype_events = meta.get("dtype_correction_events", [])
    assert len(dtype_events) == 0


def test_fix2_skewness_remediation_non_negative():
    """FIX 2/3: Highly skewed numeric column (skew > 2.0, non-negative) prefers Yeo-Johnson default method and preserves original column."""
    np.random.seed(42)
    skewed_data = np.random.lognormal(mean=2.0, sigma=1.5, size=200)
    df = pd.DataFrame({"usr_id": [f"u_{i}" for i in range(200)], "income": skewed_data})
    
    assert df["income"].skew() > 2.0

    cfg = PreparationConfig(source_dataset_id="ds_skew_log1p", preparation_mode="ANALYTICS_READY", feature_columns=["income"])
    splits_dict, meta = execute_analytics_ready_mode(df, cfg)

    df_prep = splits_dict["prepared_dataset"]
    
    # Original feature preserved
    assert "income" in df_prep.columns
    # Primary Yeo-Johnson transformed feature added
    assert "income_yeo_johnson" in df_prep.columns
    
    # Skewness of transformed feature should be reduced
    assert abs(df_prep["income_yeo_johnson"].skew()) < abs(df_prep["income"].skew())

    skew_decisions = meta.get("skewness_decisions", [])
    yj_decisions = [d for d in skew_decisions if d.get("column") == "income"]
    assert len(yj_decisions) == 1
    assert yj_decisions[0]["transformation_applied"] is True
    assert yj_decisions[0]["method"] == "yeo_johnson"


def test_fix2_skewness_remediation_negative_values():
    """FIX 2/3: Highly skewed numeric column with negative values uses Yeo-Johnson transformation."""
    np.random.seed(42)
    skewed_data = np.random.lognormal(mean=2.0, sigma=1.5, size=200) - 50.0
    df = pd.DataFrame({"usr_id": [f"u_{i}" for i in range(200)], "profit_loss": skewed_data})

    cfg = PreparationConfig(source_dataset_id="ds_skew_yj", preparation_mode="ANALYTICS_READY", feature_columns=["profit_loss"])
    splits_dict, meta = execute_analytics_ready_mode(df, cfg)

    df_prep = splits_dict["prepared_dataset"]
    
    assert "profit_loss" in df_prep.columns
    assert "profit_loss_yeo_johnson" in df_prep.columns

    skew_decisions = meta.get("skewness_decisions", [])
    yj_decisions = [d for d in skew_decisions if d.get("column") == "profit_loss"]
    assert len(yj_decisions) == 1
    assert yj_decisions[0]["transformation_applied"] is True
    assert yj_decisions[0]["method"] == "yeo_johnson"


def test_fix2_collision_safe_naming():
    """FIX 2/3: Transformed feature names must be collision-safe when target name already exists."""
    np.random.seed(42)
    skewed_data = np.random.lognormal(mean=2.0, sigma=1.5, size=200)
    # Pre-populate column 'sales_yeo_johnson' in input dataframe
    df = pd.DataFrame({"usr_id": [f"u_{i}" for i in range(200)], "sales": skewed_data, "sales_yeo_johnson": np.zeros(200)})

    cfg = PreparationConfig(source_dataset_id="ds_collision", preparation_mode="ANALYTICS_READY", feature_columns=["sales", "sales_yeo_johnson"])
    splits_dict, meta = execute_analytics_ready_mode(df, cfg)

    df_prep = splits_dict["prepared_dataset"]
    
    # Original columns preserved
    assert "sales" in df_prep.columns
    assert "sales_yeo_johnson" in df_prep.columns
    # Collision-safe new column generated
    assert "sales_yeo_johnson_1" in df_prep.columns


def test_analytics_ready_mandatory_quality_gate_pass():
    """Analytics Ready quality gate passes and export verification reloads valid dataset artifact."""
    df_raw = pd.DataFrame({
        "usr_id": [f"u_{i}" for i in range(50)],
        "age_str": [f"{20 + i}" if i % 5 != 0 else "N/A" for i in range(50)],
        "score": np.random.lognormal(mean=1.5, sigma=1.2, size=50)
    })

    cfg = PreparationConfig(source_dataset_id="ds_e2e_gate", preparation_mode="ANALYTICS_READY", feature_columns=["age_str", "score"])
    splits_dict, meta = execute_analytics_ready_mode(df_raw, cfg)

    val_rep = execute_final_validation_gate(
        df_dict=splits_dict,
        mode="ANALYTICS_READY",
        source_df=df_raw,
        manifest_data=meta
    )

    assert val_rep.is_valid is True
    assert val_rep.total_missing_cells == 0
    assert "numeric_shaped_object_coercion_check" in val_rep.checks_passed
    assert "skewness_resolution_check" in val_rep.checks_passed
    assert len(val_rep.checks_failed) == 0

    # Manifest verification
    manifest = build_dataset_manifest(
        dataset_id="ds_e2e_gate",
        preparation_id="prep_e2e_gate",
        source_version_id="v1",
        preparation_mode="ANALYTICS_READY",
        target_column=None,
        feature_columns=meta["selected_raw_feature_columns"],
        excluded_columns=[],
        transformations={},
        df_splits=splits_dict,
        validation_status=val_rep.status,
        warnings=val_rep.warnings,
        quality_summary=meta["quality_summary"]
    )

    # Package and export verification (Gate G)
    pkg = build_and_export_artifact_package(
        dataset_id="ds_e2e_gate",
        preparation_id="prep_e2e_gate",
        mode="ANALYTICS_READY",
        df_splits=splits_dict,
        manifest_data=manifest.model_dump(),
        validation_report=val_rep,
        output_format="csv"
    )

    assert "prepared_dataset" in pkg["artifact_paths"]
    exported_csv_path = pkg["artifact_paths"]["prepared_dataset"]
    
    # Reload artifact from disk to confirm Gate G
    reloaded = pd.read_csv(exported_csv_path)
    assert len(reloaded) == len(df_raw)
    assert reloaded.isna().sum().sum() == 0


def test_fix3_direction_aware_left_skew():
    """FIX 3: Left-skewed data (skew < -2.0) must try Yeo-Johnson / reflect_log1p, NOT raw log1p."""
    np.random.seed(42)
    # Generate strongly left-skewed distribution
    left_skewed_data = 100.0 - np.random.lognormal(mean=2.0, sigma=1.5, size=200)
    df = pd.DataFrame({"usr_id": [f"u_{i}" for i in range(200)], "left_skewed": left_skewed_data})

    assert df["left_skewed"].skew() < -2.0

    cfg = PreparationConfig(source_dataset_id="ds_left_skew", preparation_mode="ANALYTICS_READY", feature_columns=["left_skewed"])
    splits_dict, meta = execute_analytics_ready_mode(df, cfg)

    skew_decisions = meta.get("skewness_decisions", [])
    left_decisions = [d for d in skew_decisions if d.get("column") == "left_skewed"]
    assert len(left_decisions) == 1
    
    # Must use yeo_johnson or reflect_log1p (NOT raw log1p)
    chosen_method = left_decisions[0]["method"]
    assert chosen_method in ["yeo_johnson", "reflect_log1p"]
    assert "log1p" not in left_decisions[0].get("all_methods_tried", []) or left_decisions[0]["method"] != "log1p"


def test_fix3_outcome_verified_gating_failure():
    """FIX 3: Residual skewness >= 2.0 MUST cause skewness_resolution_check to FAIL and status to be REVIEW_REQUIRED / FAILED_VALIDATION."""
    # Create an artificial decision dictionary representing unresolvable residual skewness
    mock_meta = {
        "mode": "ANALYTICS_READY",
        "selected_raw_feature_columns": ["stubborn_feat"],
        "transformed_feature_columns": ["stubborn_feat", "stubborn_feat_yeo_johnson"],
        "quality_summary": {
            "skewness_decisions": [
                {
                    "column": "stubborn_feat",
                    "transformed_column": "stubborn_feat_yeo_johnson",
                    "method": "yeo_johnson",
                    "all_methods_tried": ["yeo_johnson", "log1p"],
                    "best_achievable_skew": 2.85,
                    "skew_before": 4.50,
                    "skew_after": 2.85,
                    "transformation_applied": True,
                    "residual_skew_above_threshold": True,
                    "reason": "Residual skewness remains above threshold."
                }
            ]
        },
        "skewness_decisions": [
            {
                "column": "stubborn_feat",
                "transformed_column": "stubborn_feat_yeo_johnson",
                "method": "yeo_johnson",
                "all_methods_tried": ["yeo_johnson", "log1p"],
                "best_achievable_skew": 2.85,
                "skew_before": 4.50,
                "skew_after": 2.85,
                "transformation_applied": True,
                "residual_skew_above_threshold": True,
                "reason": "Residual skewness remains above threshold."
            }
        ]
    }

    df_dict = {
        "prepared_dataset": pd.DataFrame({
            "stubborn_feat": np.random.lognormal(mean=2.0, sigma=2.0, size=200),
            "stubborn_feat_yeo_johnson": np.random.lognormal(mean=2.0, sigma=1.8, size=200)
        })
    }

    val_rep = execute_final_validation_gate(
        df_dict=df_dict,
        mode="ANALYTICS_READY",
        manifest_data=mock_meta
    )

    # GATE ON OUTCOME: Residual skew >= 2.0 MUST NOT pass silently!
    assert val_rep.is_valid is False
    assert "skewness_resolution_check" in val_rep.checks_failed
    assert val_rep.status in [ReadinessStatus.REVIEW_REQUIRED, ReadinessStatus.FAILED_VALIDATION]


def test_analytics_ready_warning_reconciliation_contract():
    """
    Regression Test for Analytics Ready Warning Reconciliation:
    1. Successfully transformed skewed column -> No EXTREME_SKEW warning emitted.
    2. Explicit ordinal/binary exemption -> No EXTREME_SKEW warning emitted.
    3. Generated transformed features -> No duplicate warnings.
    4. Unresolved skew -> Retains warning and triggers REVIEW_REQUIRED.
    5. Clean dataset -> validation_status = READY, is_valid = True, quality_contract_met = True, checks_failed = [].
    """
    np.random.seed(42)

    # Dataset with 1 successfully transformed skewed feature, 1 ordinal feature (unique <= 5), 1 binary feature
    df_clean = pd.DataFrame({
        "usr_id": [f"u_{i}" for i in range(200)],
        "income": np.random.lognormal(mean=2.0, sigma=1.5, size=200),  # Heavy positive skew
        "rating_ordinal": np.random.choice([1, 2, 3, 4, 5], size=200, p=[0.7, 0.15, 0.1, 0.03, 0.02]),  # Skewed ordinal
        "is_active": np.random.choice([0, 1], size=200, p=[0.9, 0.1])  # Skewed binary
    })

    cfg = PreparationConfig(
        source_dataset_id="ds_reconcile_clean",
        preparation_mode="ANALYTICS_READY",
        feature_columns=["income", "rating_ordinal", "is_active"]
    )
    splits_dict, meta = execute_analytics_ready_mode(df_clean, cfg)

    val_rep = execute_final_validation_gate(
        df_dict=splits_dict,
        mode="ANALYTICS_READY",
        source_df=df_clean,
        manifest_data=meta
    )

    # 1. Verification of Clean Dataset Resolution
    assert val_rep.is_valid is True
    assert val_rep.status == ReadinessStatus.READY
    assert len(val_rep.checks_failed) == 0
    assert len(val_rep.warnings) == 0
    assert val_rep.quality_summary["quality_contract_met"] is True

    # Check manifest consistency
    manifest = build_dataset_manifest(
        dataset_id="ds_reconcile_clean",
        preparation_id="prep_reconcile_clean",
        source_version_id="v1",
        preparation_mode="ANALYTICS_READY",
        target_column=None,
        feature_columns=meta["selected_raw_feature_columns"],
        excluded_columns=[],
        transformations={},
        df_splits=splits_dict,
        validation_status=val_rep.status,
        warnings=val_rep.warnings,
        quality_summary=meta["quality_summary"]
    )
    assert manifest.validation_status == ReadinessStatus.READY
    assert len(manifest.warnings) == 0

    # 2. Dataset with 1 unresolved skewed column that cannot be remediated
    mock_unresolved_meta = {
        "mode": "ANALYTICS_READY",
        "selected_raw_feature_columns": ["stubborn_skew"],
        "transformed_feature_columns": ["stubborn_skew"],
        "quality_summary": {
            "skewness_decisions": [
                {
                    "column": "stubborn_skew",
                    "transformed_column": None,
                    "method": "rejected_all",
                    "all_methods_tried": ["yeo_johnson"],
                    "best_achievable_skew": 3.5,
                    "skew_before": 3.5,
                    "skew_after": 3.5,
                    "transformation_applied": False,
                    "residual_skew_above_threshold": True,
                    "reason": "All candidate transforms worsened skewness."
                }
            ]
        },
        "skewness_decisions": [
            {
                "column": "stubborn_skew",
                "transformed_column": None,
                "method": "rejected_all",
                "all_methods_tried": ["yeo_johnson"],
                "best_achievable_skew": 3.5,
                "skew_before": 3.5,
                "skew_after": 3.5,
                "transformation_applied": False,
                "residual_skew_above_threshold": True,
                "reason": "All candidate transforms worsened skewness."
            }
        ]
    }

    df_unresolved = {
        "prepared_dataset": pd.DataFrame({
            "usr_id": [f"u_{i}" for i in range(200)],
            "stubborn_skew": np.random.lognormal(mean=2.5, sigma=2.0, size=200)
        })
    }

    val_rep_unresolved = execute_final_validation_gate(
        df_dict=df_unresolved,
        mode="ANALYTICS_READY",
        manifest_data=mock_unresolved_meta,
        warnings=[
            PreparationWarning(
                warning_id="warn_stubborn",
                category="EXTREME_SKEW",
                severity="MEDIUM",
                message="Numerical feature 'stubborn_skew' is heavily skewed.",
                affected_columns=["stubborn_skew"],
                evidence={"column": "stubborn_skew", "skewness": 3.5},
                recommendation="Review feature distribution."
            )
        ]
    )

    # Unresolved skew MUST retain warning & cause check failure
    assert val_rep_unresolved.is_valid is False
    assert "skewness_resolution_check" in val_rep_unresolved.checks_failed
    assert any(w.category == "EXTREME_SKEW" for w in val_rep_unresolved.warnings)


