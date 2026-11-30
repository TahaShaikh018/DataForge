import time
from typing import Dict, Any, List, Optional
import pandas as pd

from backend.prep.models import PreparationManifest, ReadinessStatus, PreparationWarning

def build_transformations_summary(
    fitted_params: Optional[Dict[str, Any]] = None,
    requested_transformations: Optional[Dict[str, Any]] = None,
    quality_summary: Optional[Dict[str, Any]] = None,
    imputation_decisions: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    Builds a truthful, structured summary of all applied transformations,
    including imputation, encoding, scaling, datetime extraction, and feature engineering.
    """
    summary: Dict[str, Any] = {}
    fitted = fitted_params or {}
    req = requested_transformations or {}
    qs = quality_summary or {}

    # Find imputation decisions (Analytics Ready mode or explicit log)
    imp_decisions = imputation_decisions
    if imp_decisions is None:
        if "imputation_decisions" in qs and isinstance(qs["imputation_decisions"], list):
            imp_decisions = qs["imputation_decisions"]
        elif "imputation_decisions" in req and isinstance(req["imputation_decisions"], list):
            imp_decisions = req["imputation_decisions"]
        elif "imputation_decisions" in fitted and isinstance(fitted["imputation_decisions"], list):
            imp_decisions = fitted["imputation_decisions"]

    # 1. Imputation
    imputers = fitted.get("imputers") or fitted.get("imputation") or {}
    
    if imp_decisions is not None and isinstance(imp_decisions, list):
        if len(imp_decisions) > 0:
            imp_cols = [d["column"] for d in imp_decisions if isinstance(d, dict) and "column" in d]
            summary["imputation"] = {
                "applied": True,
                "affected_columns": imp_cols,
                "column_count": len(imp_cols),
                "details": {
                    d["column"]: {
                        "original_missing_count": int(d.get("original_missing_count", d.get("missing_count", 0))),
                        "original_missing_percentage": float(d.get("original_missing_percentage", d.get("missingness_percentage", 0.0))),
                        "detected_semantic_type": str(d.get("detected_semantic_type", d.get("semantic_role", "UNKNOWN"))),
                        "selected_imputation_method": str(d.get("selected_imputation_method", d.get("strategy", "auto"))),
                        "number_of_values_filled": int(d.get("number_of_values_filled", d.get("missing_count", 0))),
                        "was_missing_indicator_created": bool(d.get("was_missing_indicator_created", d.get("indicator_created", d.get("indicator_added") is not None))),
                        "indicator_column_name": d.get("indicator_column_name", d.get("indicator_added")),
                        "rationale": str(d.get("rationale", "")),
                        "strategy": str(d.get("strategy", d.get("selected_imputation_method", "auto"))),
                        "indicator_added": d.get("indicator_added", d.get("indicator_column_name"))
                    }
                    for d in imp_decisions if isinstance(d, dict) and "column" in d
                }
            }
        else:
            summary["imputation"] = {"applied": False, "affected_columns": [], "column_count": 0, "details": {}}
    elif imputers and isinstance(imputers, dict):
        imp_cols = list(imputers.keys())
        summary["imputation"] = {
            "applied": True,
            "affected_columns": imp_cols,
            "column_count": len(imp_cols),
            "details": {
                col: {
                    "original_missing_count": info.get("original_missing_count", info.get("missing_count", 0)) if isinstance(info, dict) else 0,
                    "original_missing_percentage": info.get("original_missing_percentage", info.get("missingness_percentage", 0.0)) if isinstance(info, dict) else 0.0,
                    "detected_semantic_type": info.get("detected_semantic_type", "NUMERIC" if isinstance(info, dict) and info.get("is_numeric") else "UNKNOWN"),
                    "selected_imputation_method": info.get("strategy", "auto") if isinstance(info, dict) else "auto",
                    "number_of_values_filled": info.get("number_of_values_filled", info.get("missing_count", 0)) if isinstance(info, dict) else 0,
                    "was_missing_indicator_created": bool(info.get("was_missing_indicator_created", False)) if isinstance(info, dict) else False,
                    "indicator_column_name": info.get("indicator_column_name") if isinstance(info, dict) else None,
                    "rationale": info.get("rationale", "") if isinstance(info, dict) else "",
                    "strategy": info.get("strategy", "auto") if isinstance(info, dict) else "auto",
                    "fill_value": info.get("fill_value") if isinstance(info, dict) else info,
                    "is_numeric": info.get("is_numeric", False) if isinstance(info, dict) else False
                }
                for col, info in imputers.items()
            }
        }
    else:
        summary["imputation"] = {"applied": False, "affected_columns": [], "column_count": 0, "details": {}}

    # 2. Encoding
    encoders = fitted.get("encoders") or fitted.get("encoding") or {}
    if encoders and isinstance(encoders, dict):
        enc_cols = list(encoders.keys())
        summary["encoding"] = {
            "applied": True,
            "affected_columns": enc_cols,
            "column_count": len(enc_cols),
            "details": {
                col: {
                    "method": info.get("type", "unknown") if isinstance(info, dict) else "unknown",
                    "categories": info.get("categories") if isinstance(info, dict) else None,
                    "mapping": info.get("mapping") if isinstance(info, dict) else None
                }
                for col, info in encoders.items()
            }
        }
    else:
        summary["encoding"] = {"applied": False, "affected_columns": [], "column_count": 0, "details": {}}

    # 3. Scaling
    scalers = fitted.get("scalers") or fitted.get("scaling") or {}
    if scalers and isinstance(scalers, dict):
        scale_cols = list(scalers.keys())
        summary["scaling"] = {
            "applied": True,
            "affected_columns": scale_cols,
            "column_count": len(scale_cols),
            "details": {
                col: {
                    "method": info.get("type", "standard") if isinstance(info, dict) else "standard",
                    "mean": info.get("mean") if isinstance(info, dict) else None,
                    "std": info.get("std") if isinstance(info, dict) else None,
                    "min": info.get("min") if isinstance(info, dict) else None,
                    "max": info.get("max") if isinstance(info, dict) else None,
                    "median": info.get("median") if isinstance(info, dict) else None,
                    "iqr": info.get("iqr") if isinstance(info, dict) else None
                }
                for col, info in scalers.items()
            }
        }
    else:
        summary["scaling"] = {"applied": False, "affected_columns": [], "column_count": 0, "details": {}}

    # 4. Datetime
    dt = fitted.get("datetime") or fitted.get("datetime_extraction") or {}
    if dt and isinstance(dt, dict):
        dt_cols = list(dt.keys())
        summary["datetime"] = {
            "applied": True,
            "affected_columns": dt_cols,
            "column_count": len(dt_cols),
            "details": dt
        }
    else:
        summary["datetime"] = {"applied": False, "affected_columns": [], "column_count": 0, "details": {}}

    # 5. Feature Engineering (including Skewness Transformations)
    fe = fitted.get("feature_engineering") or fitted.get("specs") or []
    skew_decisions = qs.get("skewness_decisions") or fitted.get("skewness_decisions") or []
    
    fe_combined = list(fe) if isinstance(fe, list) else []
    if skew_decisions:
        for sd in skew_decisions:
            if isinstance(sd, dict) and sd.get("transformation_applied"):
                fe_combined.append(sd)

    if fe_combined:
        summary["feature_engineering"] = {
            "applied": True,
            "details": fe_combined
        }
    else:
        summary["feature_engineering"] = {"applied": False, "details": []}

    # 6. Dtype Corrections (FIX 1)
    dtype_events = qs.get("dtype_correction_events") or fitted.get("dtype_correction_events") or []
    if dtype_events:
        summary["dtype_corrections"] = {
            "applied": True,
            "count": len(dtype_events),
            "events": dtype_events
        }
    else:
        summary["dtype_corrections"] = {"applied": False, "count": 0, "events": []}

    return summary


def build_dataset_manifest(
    dataset_id: str,
    preparation_id: str,
    source_version_id: str,
    preparation_mode: str,
    target_column: Optional[str],
    feature_columns: List[str],
    excluded_columns: List[str],
    transformations: Dict[str, Any],
    fitted_parameters: Optional[Dict[str, Any]] = None,
    pipeline_id: Optional[str] = None,
    pipeline_version: Optional[str] = None,
    pipeline_step_count: Optional[int] = None,
    training_preparation_id: Optional[str] = None,
    training_source_version_id: Optional[str] = None,
    source_training_artifact: Optional[str] = None,
    fit_status: Optional[str] = None,
    refit_performed: Optional[bool] = None,
    transform_only: Optional[bool] = None,
    fit_scope: Optional[str] = None,
    preprocessing_fit_scope: Optional[str] = None,
    test_transform_only: Optional[bool] = None,
    input_rows: Optional[int] = None,
    output_rows: Optional[int] = None,
    target_excluded_from_features: Optional[bool] = None,
    schema_compatible: Optional[bool] = None,
    transformed_schema_matches_training: Optional[bool] = None,
    transformed_dtypes_match_training: Optional[bool] = None,
    row_conservation_passed: Optional[bool] = None,
    split_provenance_verified: Optional[bool] = None,
    split_hash: Optional[str] = None,
    source_dataset_content_hash: Optional[str] = None,
    partition_membership_hash: Optional[str] = None,
    test_partition_verified: Optional[bool] = None,
    train_test_overlap_count: Optional[int] = None,
    train_test_overlap_percentage: Optional[float] = None,
    overlap_with_train_count: Optional[int] = None,
    overlap_with_train_percentage: Optional[float] = None,
    overlap_with_validation_count: Optional[int] = None,
    overlap_with_validation_percentage: Optional[float] = None,
    test_partition_match_count: Optional[int] = None,
    test_partition_match_percentage: Optional[float] = None,
    row_id_generation_method: Optional[str] = None,
    incoming_test_row_count: Optional[int] = None,
    expected_test_row_count: Optional[int] = None,
    stored_test_row_count: Optional[int] = None,
    verification_executed: Optional[bool] = None,
    verification_status: Optional[str] = None,
    verification_reason: Optional[str] = None,
    actual_transform_executed: Optional[bool] = None,
    post_transform_validation_executed: Optional[bool] = None,
    split_provenance: Optional[Dict[str, Any]] = None,
    split_strategy: Optional[str] = None,
    split_ratios: Optional[Dict[str, float]] = None,
    df_splits: Optional[Dict[str, pd.DataFrame]] = None,
    validation_status: ReadinessStatus = ReadinessStatus.READY,
    warnings: Optional[List[PreparationWarning]] = None,
    leakage_status: str = "PASS",
    artifacts: Optional[Dict[str, str]] = None,
    checksums: Optional[Dict[str, str]] = None,
    source_feature_columns: Optional[List[str]] = None,
    transformed_feature_columns: Optional[List[str]] = None,
    feature_lineage: Optional[Dict[str, Any]] = None,
    source_row_count: Optional[int] = None,
    removed_row_count: int = 0,
    quality_summary: Optional[Dict[str, Any]] = None
) -> PreparationManifest:
    """
    Builds strongly-typed dataset manifest documenting raw input vs transformed schemas,
    feature lineage, row/column counts, validation status, leakage status, and artifact checksums.
    """
    splits = df_splits or {}
    row_counts = {split_name: len(df_s) for split_name, df_s in splits.items()}
    col_counts = {split_name: len(df_s.columns) for split_name, df_s in splits.items()}

    # Capture schema info from first output split
    first_split = list(splits.values())[0] if splits else pd.DataFrame()
    schema_info = {
        "columns": [
            {"column_name": str(col), "dtype": str(first_split[col].dtype)}
            for col in first_split.columns
        ]
    } if not first_split.empty else {"columns": []}

    prov_dict = split_provenance or {}
    stored_tr = prov_dict.get("train_row_count", 0)
    stored_va = prov_dict.get("validation_row_count", 0)
    stored_te = prov_dict.get("stored_test_row_count") or prov_dict.get("test_row_count", 0)

    train_rows = row_counts.get("train", row_counts.get("prepared_dataset", row_counts.get("inference", stored_tr)))
    val_rows = row_counts.get("val", stored_va)
    test_rows = row_counts.get("test", stored_te)
    total_prepared = sum(row_counts.values())

    src_rows = source_row_count if source_row_count is not None else total_prepared + removed_row_count
    
    transformed_cols = transformed_feature_columns
    if transformed_cols is None and not first_split.empty:
        transformed_cols = [str(c) for c in first_split.columns if str(c) != target_column]
    elif transformed_cols is None:
        transformed_cols = []

    src_feat_cols = source_feature_columns or feature_columns

    fitted_dict = fitted_parameters or {}
    trans_summary = build_transformations_summary(
        fitted_params=fitted_dict,
        requested_transformations=transformations,
        quality_summary=quality_summary
    )

    total_missing_cells = sum(int(df_s.isna().sum().sum()) for df_s in splits.values()) if splits else 0
    col_missing_percentages = {str(k): float(round(v * 100.0, 2)) for k, v in first_split.isna().mean().items()} if not first_split.empty else {}
    tot_cells = sum(int(df_s.size) for df_s in splits.values()) if splits else 0
    overall_completeness = float((tot_cells - total_missing_cells) / tot_cells) if tot_cells > 0 else 1.0

    base_quality_summary = {
        "total_cells": tot_cells,
        "total_missing_cells": total_missing_cells,
        "overall_completeness_rate": overall_completeness,
        "col_missing_percentages": col_missing_percentages
    }
    if quality_summary and isinstance(quality_summary, dict):
        base_quality_summary.update(quality_summary)

    prov_dict = split_provenance or {}
    
    s_content_hash = source_dataset_content_hash or prov_dict.get("source_dataset_content_hash") or prov_dict.get("source_dataset_hash")
    part_hash = partition_membership_hash or prov_dict.get("partition_membership_hash")
    s_hash = split_hash or prov_dict.get("split_hash")

    return PreparationManifest(
        dataset_id=dataset_id,
        preparation_id=preparation_id,
        source_version_id=source_version_id,
        preparation_mode=preparation_mode,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        target_column=target_column,
        source_feature_columns=src_feat_cols,
        selected_raw_feature_columns=feature_columns,
        feature_columns=feature_columns,
        excluded_columns=excluded_columns,
        transformed_feature_columns=transformed_cols,
        feature_lineage=feature_lineage or {},
        input_column_count=len(src_feat_cols) + (1 if target_column else 0),
        output_column_count=len(first_split.columns) if not first_split.empty else 0,
        source_row_count=src_rows,
        prepared_row_count=total_prepared,
        removed_row_count=removed_row_count,
        train_row_count=train_rows,
        val_row_count=val_rows,
        validation_row_count=val_rows,
        test_row_count=test_rows,
        transformations=trans_summary,
        fitted_parameters=fitted_dict,
        pipeline_id=pipeline_id,
        pipeline_version=pipeline_version,
        pipeline_step_count=pipeline_step_count,
        training_preparation_id=training_preparation_id,
        training_source_version_id=training_source_version_id,
        source_training_artifact=source_training_artifact,
        fit_status=fit_status,
        refit_performed=refit_performed,
        transform_only=transform_only,
        fit_scope=fit_scope,
        preprocessing_fit_scope=preprocessing_fit_scope,
        test_transform_only=test_transform_only,
        input_rows=input_rows if input_rows is not None else src_rows,
        output_rows=output_rows if output_rows is not None else total_prepared,
        target_excluded_from_features=target_excluded_from_features,
        schema_compatible=schema_compatible,
        transformed_schema_matches_training=transformed_schema_matches_training,
        transformed_dtypes_match_training=transformed_dtypes_match_training,
        row_conservation_passed=row_conservation_passed,
        split_provenance_verified=split_provenance_verified,
        split_hash=s_hash,
        source_dataset_content_hash=s_content_hash,
        partition_membership_hash=part_hash,
        test_partition_verified=test_partition_verified,
        train_test_overlap_count=train_test_overlap_count if train_test_overlap_count is not None else overlap_with_train_count,
        train_test_overlap_percentage=train_test_overlap_percentage if train_test_overlap_percentage is not None else overlap_with_train_percentage,
        overlap_with_train_count=overlap_with_train_count if overlap_with_train_count is not None else train_test_overlap_count,
        overlap_with_train_percentage=overlap_with_train_percentage if overlap_with_train_percentage is not None else train_test_overlap_percentage,
        overlap_with_validation_count=overlap_with_validation_count,
        overlap_with_validation_percentage=overlap_with_validation_percentage,
        test_partition_match_count=test_partition_match_count,
        test_partition_match_percentage=test_partition_match_percentage,
        row_id_generation_method=row_id_generation_method or prov_dict.get("row_id_generation_method", "SHA256_POSITION_CONTENT_V1"),
        incoming_test_row_count=incoming_test_row_count,
        expected_test_row_count=expected_test_row_count,
        stored_test_row_count=stored_test_row_count,
        verification_executed=verification_executed,
        verification_status=verification_status,
        verification_reason=verification_reason,
        actual_transform_executed=actual_transform_executed,
        post_transform_validation_executed=post_transform_validation_executed,
        split_strategy=split_strategy,
        split_ratios=split_ratios,
        split_provenance=prov_dict,
        row_counts=row_counts,
        column_counts=col_counts,
        schema_info=schema_info,
        validation_status=validation_status,
        warnings=warnings or [],
        leakage_status=leakage_status,
        artifacts=artifacts or {},
        checksums=checksums or {},
        total_missing_cells=total_missing_cells,
        col_missing_percentages=col_missing_percentages,
        quality_summary=base_quality_summary
    )

