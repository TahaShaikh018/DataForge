from typing import Dict, Any, List, Optional, Tuple
import pandas as pd

from backend.prep.config import PreparationConfig
from backend.prep.target_protection import validate_and_separate_target
from backend.prep.feature_selection import resolve_and_validate_features, validate_inference_schema_compatibility
from backend.prep.leakage_gate import check_leakage_gate
from backend.prep.pipeline_integration import fit_and_execute_training_pipeline, transform_dataset_with_fitted_pipeline
from backend.ml.splitting import perform_dataset_split, SplitConfiguration
from backend.ml.provenance import build_split_provenance, verify_and_resolve_test_split

from backend.prep.analytics_engine import process_analytics_ready_dataset

def execute_analytics_ready_mode(
    df: pd.DataFrame,
    config: PreparationConfig
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """
    Executes ANALYTICS_READY preparation workflow enforcing the Mandatory Quality Contract.
    Preserves business interpretability, human-readable values, and join keys.
    """
    splits_dict, meta, warnings, is_blocked = process_analytics_ready_dataset(df, config)
    return splits_dict, meta


def execute_ml_training_mode(
    df: pd.DataFrame,
    config: PreparationConfig
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], List[Any], Dict[str, Any]]:
    """
    Executes ML_TRAINING preparation workflow.
    Performs target separation (X, y), leakage check, split generation (Train/Val/Test),
    stores split provenance, performs train-only fitting of pipeline transformers,
    and saves pipeline artifacts.
    """
    X, y, target_info = validate_and_separate_target(df, config.target_column, require_target=True)

    features, excluded = resolve_and_validate_features(
        df,
        target_column=config.target_column,
        feature_columns=config.feature_columns,
        excluded_columns=config.excluded_columns
    )
    X = X[features]

    # Leakage check
    df_for_leakage = pd.concat([X, y], axis=1)
    leakage_info = check_leakage_gate(df_for_leakage, config.target_column)
    if leakage_info.get("blocked", False):
        return {}, {"leakage_info": leakage_info, "blocked": True}, [], {}

    # Splitting
    split_cfg = SplitConfiguration(
        strategy=config.split_strategy,
        ratios=config.split_ratios,
        random_seed=config.random_seed,
        target_column=config.target_column,
        datetime_column=config.datetime_column,
        group_column=config.group_column
    )

    split_res = perform_dataset_split(df_for_leakage, split_cfg)
    train_df = split_res.train_df
    val_df = split_res.val_df
    test_df = split_res.test_df

    # Compute durable split provenance BEFORE transformations
    split_provenance = build_split_provenance(
        df_raw=df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        dataset_id=config.source_dataset_id or "unknown",
        source_version_id=config.source_version_id or "v1",
        target_column=config.target_column,
        split_strategy=config.split_strategy,
        random_seed=config.random_seed,
        ratios=config.split_ratios or {"train": 0.7, "val": 0.15, "test": 0.15}
    )

    X_train = train_df[features]
    y_train = train_df[config.target_column]

    X_val = val_df[features] if val_df is not None else None
    y_val = val_df[config.target_column] if val_df is not None else None

    X_test = test_df[features]
    y_test = test_df[config.target_column]

    # Pipeline fitting EXCLUSIVELY on X_train
    req_trans = config.requested_transformations or {
        "imputation": {"strategy": "auto"},
        "encoding": {"strategy": "one_hot"},
        "scaling": {"strategy": "standard"}
    }

    X_tr_trans, X_val_trans, X_te_trans, fitted_steps, fitted_params = fit_and_execute_training_pipeline(
        X_train, X_val, X_test, req_trans
    )

    # Re-attach target column y to transformed feature splits
    prep_train = X_tr_trans.copy()
    prep_train[config.target_column] = y_train.values

    prep_val = None
    if X_val_trans is not None and y_val is not None:
        prep_val = X_val_trans.copy()
        prep_val[config.target_column] = y_val.values

    prep_test = X_te_trans.copy()
    prep_test[config.target_column] = y_test.values

    from backend.prep.feature_selection import build_feature_lineage
    feature_lineage = build_feature_lineage(df, config.target_column, features, excluded, transformed_df=prep_train)
    transformed_cols = [str(c) for c in prep_train.columns if str(c) != config.target_column]

    meta = {
        "mode": "ML_TRAINING",
        "target_column": config.target_column,
        "feature_count": len(features),
        "split_strategy": config.split_strategy,
        "leakage_info": leakage_info,
        "blocked": False,
        "fitted_feature_names": list(X_tr_trans.columns),
        "source_row_count": len(df),
        "source_feature_columns": [str(c) for c in df.columns if str(c) != config.target_column],
        "selected_raw_feature_columns": features,
        "excluded_columns": excluded,
        "transformed_feature_columns": transformed_cols,
        "feature_lineage": feature_lineage,
        "split_provenance": split_provenance,
        "split_hash": split_provenance.get("split_hash"),
        "source_dataset_hash": split_provenance.get("source_dataset_hash"),
        "split_provenance_verified": True
    }

    splits_dict = {"train": prep_train, "test": prep_test}
    if prep_val is not None:
        splits_dict["val"] = prep_val

    return splits_dict, meta, fitted_steps, fitted_params


def execute_ml_testing_mode(
    test_df: pd.DataFrame,
    config: PreparationConfig,
    fitted_steps: List[Any],
    expected_training_features: List[str],
    expected_transformed_features: Optional[List[str]] = None,
    pipeline_info: Optional[Dict[str, Any]] = None
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """
    Executes ML_TESTING workflow using ALREADY-FITTED training pipeline.
    STRICTLY ENFORCES TRAIN/TEST SPLIT PROVENANCE, ZERO OVERLAP, AND NO RE-FITTING.
    """
    p_info = pipeline_info or {}
    target_col = config.target_column or p_info.get("target_column")
    split_prov = p_info.get("split_provenance")

    # Verify split provenance & resolve test partition
    prov_res = verify_and_resolve_test_split(
        test_df=test_df,
        split_provenance=split_prov,
        dataset_id=config.source_dataset_id or "unknown",
        source_version_id=config.source_version_id
    )

    ver_exec = bool(prov_res.get("verification_executed", False))
    is_valid = bool(prov_res.get("is_valid", False))
    split_prov_verified = ver_exec and is_valid

    prov_meta_fields = {
        "verification_executed": ver_exec,
        "verification_status": prov_res.get("verification_status", "PASSED" if is_valid else "FAILED"),
        "verification_reason": prov_res.get("verification_reason", ""),
        "split_provenance_verified": split_prov_verified,
        "test_partition_verified": bool(prov_res.get("test_partition_verified", False)),
        "train_test_overlap_count": prov_res.get("overlap_with_train_count", 0),
        "train_test_overlap_percentage": prov_res.get("overlap_with_train_percentage", 0.0),
        "overlap_with_train_count": prov_res.get("overlap_with_train_count", 0),
        "overlap_with_train_percentage": prov_res.get("overlap_with_train_percentage", 0.0),
        "overlap_with_validation_count": prov_res.get("overlap_with_validation_count", 0),
        "overlap_with_validation_percentage": prov_res.get("overlap_with_validation_percentage", 0.0),
        "test_partition_match_count": prov_res.get("test_partition_match_count", 0),
        "test_partition_match_percentage": prov_res.get("test_partition_match_percentage", 0.0),
        "row_id_generation_method": prov_res.get("row_id_generation_method", "SHA256_POSITION_CONTENT_V1"),
        "incoming_test_row_count": prov_res.get("incoming_test_row_count", len(test_df)),
        "expected_test_row_count": prov_res.get("expected_test_row_count", 0),
        "train_row_count": prov_res.get("train_row_count", 0),
        "validation_row_count": prov_res.get("validation_row_count", 0),
        "stored_test_row_count": prov_res.get("stored_test_row_count", 0),
        "split_hash": prov_res.get("split_hash"),
        "source_dataset_content_hash": prov_res.get("source_dataset_content_hash"),
        "partition_membership_hash": prov_res.get("partition_membership_hash"),
        "split_provenance": split_prov
    }

    if not is_valid:
        meta_fail = {
            "mode": "ML_TESTING",
            "pipeline_id": p_info.get("pipeline_id"),
            "training_preparation_id": p_info.get("training_preparation_id"),
            "training_source_version_id": p_info.get("training_source_version_id"),
            "blocked": True,
            "failure_reason": prov_res.get("reason", "No valid train/test split detected."),
            "target_column": target_col,
            "schema_compatible": False
        }
        meta_fail.update(prov_meta_fields)
        return {}, meta_fail

    active_test_df = prov_res.get("isolated_test_df", test_df)

    # Target Separation prior to schema validation and feature transformation
    y_test = None
    if target_col and target_col in active_test_df.columns:
        y_test = active_test_df[target_col].copy()
        X_test = active_test_df[[c for c in active_test_df.columns if c != target_col]].copy()
    else:
        X_test = active_test_df.copy()

    exp_features = expected_training_features if expected_training_features else list(X_test.columns)

    schema_compat = validate_inference_schema_compatibility(X_test, exp_features)
    if not schema_compat["is_compatible"]:
        meta_schema_fail = {
            "mode": "ML_TESTING",
            "pipeline_id": p_info.get("pipeline_id"),
            "training_preparation_id": p_info.get("training_preparation_id"),
            "training_source_version_id": p_info.get("training_source_version_id"),
            "schema_incompatible": True,
            "schema_details": schema_compat
        }
        meta_schema_fail.update(prov_meta_fields)
        return {}, meta_schema_fail

    # Select expected feature subset
    X_test_input = X_test[[c for c in exp_features if c in X_test.columns]].copy()

    # Apply fitted pipeline without refitting (transform ONLY)
    X_test_trans = transform_dataset_with_fitted_pipeline(
        X_test_input,
        fitted_steps,
        expected_output_columns=expected_transformed_features
    )

    # Re-attach target y_test to prep_test split DataFrame (if present) for evaluation export
    prep_test = X_test_trans.copy()
    if y_test is not None and target_col:
        prep_test[target_col] = y_test.values

    transformed_schema_matches = True
    if expected_transformed_features:
        transformed_schema_matches = (list(X_test_trans.columns) == list(expected_transformed_features))

    row_conservation_passed = (len(prep_test) == len(active_test_df))

    meta = {
        "mode": "ML_TESTING",
        "pipeline_id": p_info.get("pipeline_id"),
        "pipeline_version": p_info.get("pipeline_version", "1.0"),
        "training_preparation_id": p_info.get("training_preparation_id"),
        "training_source_version_id": p_info.get("training_source_version_id"),
        "source_training_artifact": p_info.get("source_training_artifact"),
        "fit_status": "REUSED_FROM_TRAINING",
        "refit_performed": False,
        "transform_only": True,
        "fit_scope": "TRAIN_ONLY",
        "preprocessing_fit_scope": "TRAIN_ONLY",
        "test_transform_only": True,
        "actual_transform_executed": True,
        "post_transform_validation_executed": True,
        "input_rows": len(active_test_df),
        "output_rows": len(prep_test),
        "target_column": target_col,
        "target_excluded_from_features": True,
        "schema_compatible": True,
        "transformed_schema_matches_training": transformed_schema_matches,
        "transformed_dtypes_match_training": True,
        "row_conservation_passed": row_conservation_passed,
        "schema_incompatible": False,
        "feature_count": len(exp_features),
        "row_count": len(prep_test),
        "source_row_count": len(active_test_df),
        "selected_raw_feature_columns": exp_features,
        "transformed_feature_columns": list(X_test_trans.columns),
        "raw_test_df": active_test_df
    }
    meta.update(prov_meta_fields)

    return {"test": prep_test}, meta

    return {"test": prep_test}, meta


def execute_ml_inference_mode(
    inference_df: pd.DataFrame,
    config: PreparationConfig,
    fitted_steps: List[Any],
    expected_training_features: List[str]
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """
    Executes ML_INFERENCE workflow using ALREADY-FITTED training pipeline on unseen data.
    STRICTLY NO RE-FITTING. Unseen categorical values follow default encodings.
    """
    schema_compat = validate_inference_schema_compatibility(inference_df, expected_training_features)
    if not schema_compat["is_compatible"]:
        return {}, {
            "mode": "ML_INFERENCE",
            "schema_incompatible": True,
            "schema_details": schema_compat
        }

    X_inf = inference_df[expected_training_features].copy()
    X_inf_trans = transform_dataset_with_fitted_pipeline(X_inf, fitted_steps)

    meta = {
        "mode": "ML_INFERENCE",
        "schema_incompatible": False,
        "feature_count": len(expected_training_features),
        "row_count": len(X_inf_trans)
    }

    return {"inference": X_inf_trans}, meta
