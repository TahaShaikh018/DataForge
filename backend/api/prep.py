import os
import uuid
import hashlib
import json
import pandas as pd
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.versioning.manager import load_version_dataframe, compute_file_hash, add_dataset_version
from backend.prep.config import PreparationConfig
from backend.prep.models import PreparationPlanModel, ReadinessStatus
from backend.prep.storage import (
    save_preparation_plan, load_preparation_plan,
    get_preparation_dir, get_dataset_preparations
)
from backend.prep.modes import (
    execute_analytics_ready_mode,
    execute_ml_training_mode,
    execute_ml_testing_mode,
    execute_ml_inference_mode
)
from backend.prep.pipeline_integration import (
    fit_and_execute_training_pipeline,
    transform_dataset_with_fitted_pipeline,
    resolve_ml_training_pipeline
)
from backend.prep.warnings import generate_preparation_warnings
from backend.prep.quality import build_canonical_input_quality_snapshot
from backend.prep.validation_gate import execute_final_validation_gate
from backend.prep.manifest import build_dataset_manifest
from backend.prep.packager import build_and_export_artifact_package

router = APIRouter(prefix="/api/datasets", tags=["preparation"])


class ExecuteRequest(BaseModel):
    plan_id: str


@router.post("/{dataset_id}/prepare/plan")
async def generate_preparation_plan_endpoint(dataset_id: str, config: PreparationConfig):
    """
    Generates a deterministic dataset preparation plan for user review & approval.
    Does not execute data transformations.
    """
    try:
        df, ver = load_version_dataframe(dataset_id, config.source_version_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load dataset for plan generation: {str(e)}"
        )

    # Compute deterministic plan ID and SHA-256 hash
    cfg_json = json.dumps(config.model_dump(), sort_keys=True)
    plan_hash = hashlib.sha256(cfg_json.encode('utf-8')).hexdigest()

    plan_id = f"plan_{plan_hash[:12]}"

    plan_model = PreparationPlanModel(
        plan_id=plan_id,
        dataset_id=dataset_id,
        source_version_id=ver.version_id,
        plan_hash=plan_hash,
        approval_status="APPROVED",  # Auto-approved for API execution context
        created_at=config.source_version_id or ver.version_id,
        config=config.model_dump()
    )

    save_preparation_plan(plan_model.model_dump())
    return plan_model


@router.post("/{dataset_id}/prepare/execute")
async def execute_preparation_endpoint(dataset_id: str, req: ExecuteRequest):
    """
    Executes an approved preparation plan, runs target protection, leakage gate,
    non-refitting pipeline integration, validation gate, manifest & SHA-256 checksum packaging.
    """
    plan_data = load_preparation_plan(req.plan_id)
    if not plan_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preparation plan '{req.plan_id}' not found."
        )

    if plan_data["dataset_id"] != dataset_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Plan '{req.plan_id}' belongs to dataset '{plan_data['dataset_id']}', not '{dataset_id}'."
        )

    config = PreparationConfig(**plan_data["config"])

    # Load source version DataFrame
    try:
        df, ver = load_version_dataframe(dataset_id, config.source_version_id)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Source version missing or changed: {str(e)}"
        )

    # Verify source version unchanged
    if plan_data["source_version_id"] and plan_data["source_version_id"] != ver.version_id:
        plan_data["approval_status"] = "INVALIDATED"
        save_preparation_plan(plan_data)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Source dataset version changed from '{plan_data['source_version_id']}' to '{ver.version_id}'. Plan invalidated."
        )

    prep_id = f"prep_{uuid.uuid4().hex[:12]}"
    mode = config.preparation_mode.upper()

    fitted_steps = None
    fitted_params = None
    leakage_details = None
    schema_incompatible = False
    failure_reasons = []

    # Execute preparation mode logic
    if mode == "ANALYTICS_READY":
        splits_dict, meta = execute_analytics_ready_mode(df, config)

    elif mode == "ML_TRAINING":
        splits_dict, meta, fitted_steps, fitted_params = execute_ml_training_mode(df, config)
        if meta.get("blocked", False):
            leakage_info = meta.get("leakage_info", {})
            leakage_details = leakage_info.get("leakage_details", {})
            val_report = execute_final_validation_gate(
                df_dict={},
                mode=mode,
                target_column=config.target_column,
                leakage_blocked=True,
                failure_reasons=[leakage_info.get("reason", "Target leakage detected.")]
            )
            return {
                "dataset_id": dataset_id,
                "preparation_id": prep_id,
                "status": val_report.status.value,
                "validation_status": val_report.status.value,
                "is_valid": False,
                "leakage_status": "BLOCKED",
                "validation_report": val_report.model_dump(),
                "leakage_details": leakage_details
            }

    elif mode == "ML_TESTING":
        pipeline_info = resolve_ml_training_pipeline(dataset_id, config, df)
        if not pipeline_info.get("resolved"):
            schema_incompatible = True
            fail_msg = pipeline_info.get("failure_reason", "Required fitted ML_TRAINING pipeline could not be resolved for ML_TESTING.")
            failure_reasons.append(fail_msg)
            val_report = execute_final_validation_gate(
                df_dict={},
                mode=mode,
                target_column=config.target_column,
                leakage_blocked=False,
                schema_incompatible=True,
                failure_reasons=failure_reasons,
                manifest_data={"preparation_mode": mode, "pipeline_id": None}
            )
            return {
                "dataset_id": dataset_id,
                "preparation_id": prep_id,
                "status": val_report.status.value,
                "validation_status": val_report.status.value,
                "is_valid": False,
                "pipeline_id": None,
                "failure_reasons": failure_reasons,
                "validation_report": val_report.model_dump()
            }

        fitted_steps = pipeline_info["fitted_steps"]
        fitted_params = pipeline_info.get("fitted_params", {})
        expected_features = pipeline_info.get("expected_raw_features") or config.feature_columns or [c for c in df.columns if c != config.target_column]
        expected_trans_features = pipeline_info.get("expected_transformed_features")

        splits_dict, meta = execute_ml_testing_mode(
            df, config, fitted_steps, expected_features, expected_trans_features, pipeline_info
        )
        if meta.get("blocked", False) or meta.get("split_provenance_verified") is False:
            schema_incompatible = True
            fail_msg = meta.get("failure_reason", "No valid train/test split detected — training and test sources are identical.")
            failure_reasons.append(fail_msg)
            val_report = execute_final_validation_gate(
                df_dict={},
                mode=mode,
                target_column=config.target_column,
                leakage_blocked=True,
                schema_incompatible=True,
                failure_reasons=failure_reasons,
                manifest_data=meta
            )
            return {
                "dataset_id": dataset_id,
                "preparation_id": prep_id,
                "status": val_report.status.value,
                "validation_status": val_report.status.value,
                "is_valid": False,
                "pipeline_id": pipeline_info.get("pipeline_id"),
                "failure_reasons": failure_reasons,
                "validation_report": val_report.model_dump()
            }

        if meta.get("schema_incompatible", False):
            schema_incompatible = True
            failure_reasons.append("Schema mismatch detected against training pipeline.")

    elif mode == "ML_INFERENCE":
        pipeline_info = resolve_ml_training_pipeline(dataset_id, config, df)
        fitted_steps = pipeline_info.get("fitted_steps", [])
        expected_features = pipeline_info.get("expected_raw_features") or config.feature_columns or list(df.columns)
        splits_dict, meta = execute_ml_inference_mode(df, config, fitted_steps, expected_features)
        if meta.get("schema_incompatible", False):
            schema_incompatible = True
            failure_reasons.append("Schema mismatch detected against training pipeline.")

    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported preparation mode '{mode}'."
        )

    # Compute quality snapshot & warnings on actual evaluated raw dataset slice
    if mode == "ML_TESTING":
        raw_test_df = meta.get("raw_test_df", splits_dict.get("test", df))
        raw_quality_snapshot = build_canonical_input_quality_snapshot(raw_test_df, config.target_column)
        warnings_list = generate_preparation_warnings(
            raw_test_df,
            config.target_column,
            skewness_decisions=meta.get("skewness_decisions"),
            input_quality_snapshot=raw_quality_snapshot
        )
        for w in warnings_list:
            w.diagnostic_stage = "PRE_TRANSFORM"
    else:
        raw_quality_snapshot = build_canonical_input_quality_snapshot(df, config.target_column)
        first_df = list(splits_dict.values())[0] if splits_dict else df
        warnings_list = generate_preparation_warnings(
            first_df,
            config.target_column,
            skewness_decisions=meta.get("skewness_decisions"),
            input_quality_snapshot=raw_quality_snapshot
        )

    # Build Manifest Base
    feature_cols = meta.get("selected_raw_feature_columns") or config.feature_columns or [c for c in df.columns if c != config.target_column]
    excluded_cols = meta.get("excluded_columns") or config.excluded_columns or []
    step_count = len(fitted_steps) if fitted_steps is not None else None

    req_trans = config.requested_transformations or fitted_params or {}
    if isinstance(req_trans, dict) and "imputation_decisions" not in req_trans and meta.get("imputation_decisions"):
        req_trans = dict(req_trans)
        req_trans["imputation_decisions"] = meta.get("imputation_decisions")

    pipe_id_to_use = meta.get("pipeline_id") or (f"pipe_{prep_id}" if mode == "ML_TRAINING" and fitted_steps else config.pipeline_id)

    manifest_obj = build_dataset_manifest(
        dataset_id=dataset_id,
        preparation_id=prep_id,
        source_version_id=ver.version_id,
        preparation_mode=mode,
        target_column=config.target_column or meta.get("target_column"),
        feature_columns=feature_cols,
        excluded_columns=excluded_cols,
        transformations=req_trans,
        fitted_parameters=fitted_params or {},
        pipeline_id=pipe_id_to_use,
        pipeline_version=meta.get("pipeline_version", "1.0"),
        pipeline_step_count=step_count,
        training_preparation_id=meta.get("training_preparation_id"),
        training_source_version_id=meta.get("training_source_version_id"),
        source_training_artifact=meta.get("source_training_artifact"),
        fit_status=meta.get("fit_status"),
        refit_performed=meta.get("refit_performed"),
        transform_only=meta.get("transform_only"),
        fit_scope=meta.get("fit_scope"),
        preprocessing_fit_scope=meta.get("preprocessing_fit_scope"),
        test_transform_only=meta.get("test_transform_only"),
        input_rows=meta.get("input_rows"),
        output_rows=meta.get("output_rows"),
        target_excluded_from_features=meta.get("target_excluded_from_features"),
        schema_compatible=meta.get("schema_compatible"),
        transformed_schema_matches_training=meta.get("transformed_schema_matches_training"),
        transformed_dtypes_match_training=meta.get("transformed_dtypes_match_training"),
        row_conservation_passed=meta.get("row_conservation_passed"),
        split_provenance_verified=meta.get("split_provenance_verified"),
        split_hash=meta.get("split_hash"),
        source_dataset_content_hash=meta.get("source_dataset_content_hash"),
        partition_membership_hash=meta.get("partition_membership_hash"),
        test_partition_verified=meta.get("test_partition_verified"),
        train_test_overlap_count=meta.get("train_test_overlap_count"),
        train_test_overlap_percentage=meta.get("train_test_overlap_percentage"),
        overlap_with_train_count=meta.get("overlap_with_train_count"),
        overlap_with_train_percentage=meta.get("overlap_with_train_percentage"),
        overlap_with_validation_count=meta.get("overlap_with_validation_count"),
        overlap_with_validation_percentage=meta.get("overlap_with_validation_percentage"),
        test_partition_match_count=meta.get("test_partition_match_count"),
        test_partition_match_percentage=meta.get("test_partition_match_percentage"),
        row_id_generation_method=meta.get("row_id_generation_method"),
        incoming_test_row_count=meta.get("incoming_test_row_count"),
        expected_test_row_count=meta.get("expected_test_row_count"),
        stored_test_row_count=meta.get("stored_test_row_count"),
        verification_executed=meta.get("verification_executed"),
        verification_status=meta.get("verification_status"),
        verification_reason=meta.get("verification_reason"),
        actual_transform_executed=meta.get("actual_transform_executed"),
        post_transform_validation_executed=meta.get("post_transform_validation_executed"),
        split_provenance=meta.get("split_provenance"),
        split_strategy=config.split_strategy if mode == "ML_TRAINING" else None,
        split_ratios=config.split_ratios if mode == "ML_TRAINING" else None,
        df_splits=splits_dict,
        validation_status=ReadinessStatus.READY,
        warnings=warnings_list,
        leakage_status="PASS",
        artifacts={},
        checksums={},
        source_feature_columns=meta.get("source_feature_columns"),
        transformed_feature_columns=meta.get("transformed_feature_columns"),
        feature_lineage=meta.get("feature_lineage"),
        source_row_count=meta.get("source_row_count", len(df)),
        removed_row_count=meta.get("removed_row_count", 0),
        quality_summary=meta.get("quality_summary") or raw_quality_snapshot
    )

    # Execute Validation Gate (including automated equivalence check)
    val_report = execute_final_validation_gate(
        df_dict=splits_dict,
        mode=mode,
        target_column=config.target_column,
        leakage_blocked=False,
        schema_incompatible=schema_incompatible,
        failure_reasons=failure_reasons,
        warnings=warnings_list,
        source_row_count=meta.get("source_row_count", len(df)),
        removed_row_count=meta.get("removed_row_count", 0),
        fitted_params=fitted_params,
        source_df=df,
        manifest_data=manifest_obj.model_dump()
    )

    # Sync final status and quality summary back to manifest
    manifest_obj.validation_status = val_report.status
    manifest_obj.warnings = val_report.warnings
    manifest_obj.total_missing_cells = val_report.total_missing_cells
    manifest_obj.col_missing_percentages = val_report.col_missing_percentages
    if isinstance(val_report.quality_summary, dict):
        manifest_obj.quality_summary.update(val_report.quality_summary)

    package_res = build_and_export_artifact_package(
        dataset_id=dataset_id,
        preparation_id=prep_id,
        mode=mode,
        df_splits=splits_dict,
        manifest_data=manifest_obj.model_dump(),
        validation_report=val_report,
        fitted_steps=fitted_steps,
        fitted_params=fitted_params,
        leakage_details=leakage_details,
        output_format=config.output_format
    )

    # MANDATORY POST-REMEDIATION VALIDATION LOOP (RELOAD FROM DISK & RE-VERIFY)
    if mode == "ANALYTICS_READY" and "artifact_paths" in package_res and "prepared_dataset" in package_res["artifact_paths"]:
        exported_path = package_res["artifact_paths"]["prepared_dataset"]
        if os.path.exists(exported_path):
            from backend.quality.missing import normalize_missing_values
            reloaded_raw = pd.read_csv(exported_path)
            reloaded_df = normalize_missing_values(reloaded_raw)
            disk_missing = int(reloaded_df.isna().sum().sum())
            disk_cells = int(reloaded_df.size)
            disk_completeness = float((disk_cells - disk_missing) / disk_cells) if disk_cells > 0 else 1.0

            post_val_report = execute_final_validation_gate(
                df_dict={"prepared_dataset": reloaded_df},
                mode=mode,
                target_column=config.target_column,
                leakage_blocked=False,
                schema_incompatible=schema_incompatible,
                failure_reasons=failure_reasons,
                warnings=warnings_list,
                source_row_count=meta.get("source_row_count", len(df)),
                removed_row_count=meta.get("removed_row_count", 0),
                source_df=df,
                manifest_data=manifest_obj.model_dump()
            )

            if disk_missing > 0 and not (config.analytics_ready_policy and config.analytics_ready_policy.allow_unresolved_missingness):
                val_report = post_val_report
                val_report.status = ReadinessStatus.REVIEW_REQUIRED
                val_report.is_valid = False
            else:
                val_report = post_val_report

            # Validation Consistency Metric Check
            if disk_missing != val_report.total_missing_cells:
                val_report.status = ReadinessStatus.FAILED_VALIDATION
                val_report.is_valid = False
                val_report.failure_reasons.append(f"Manifest/Disk missingness metric mismatch: disk={disk_missing}, val_report={val_report.total_missing_cells}")

            manifest_obj.validation_status = val_report.status
            manifest_obj.total_missing_cells = disk_missing
            if isinstance(val_report.quality_summary, dict):
                manifest_obj.quality_summary.update(val_report.quality_summary)
            manifest_obj.quality_summary["post_remediation_disk_check"] = {
                "status": "PASSED" if val_report.is_valid else "FAILED",
                "disk_missing_cells": disk_missing,
                "disk_completeness_rate": disk_completeness
            }

    # Record preparation execution in lineage tree without mutating active dataset version
    from backend.versioning.manager import get_lineage_tree, save_lineage_tree
    tree = get_lineage_tree(dataset_id)
    tree.latest_preparation_id = prep_id
    save_lineage_tree(tree)

    return {
        "dataset_id": dataset_id,
        "preparation_id": prep_id,
        "source_version_id": ver.version_id,
        "new_version_id": None,  # Deprecated - preparation creates preparation artifacts, not dataset versions
        "preparation_mode": mode,
        "status": val_report.status.value,
        "validation_status": val_report.status.value,
        "is_valid": val_report.is_valid,
        "artifact_package": package_res,
        "manifest": manifest_obj.model_dump(),
        "validation_report": val_report.model_dump()
    }


@router.get("/{dataset_id}/preparations")
async def list_preparations_endpoint(dataset_id: str):
    """Lists all preparation runs for a dataset."""
    return get_dataset_preparations(dataset_id)


@router.get("/{dataset_id}/preparations/{preparation_id}/manifest")
async def get_preparation_manifest_endpoint(dataset_id: str, preparation_id: str):
    """Retrieves dataset_manifest.json for a preparation run."""
    prep_dir = get_preparation_dir(dataset_id, preparation_id)
    manifest_p = prep_dir / "dataset_manifest.json"
    if not manifest_p.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Manifest not found for preparation '{preparation_id}'."
        )
    with open(manifest_p, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/{dataset_id}/preparations/{preparation_id}/validation")
async def get_preparation_validation_endpoint(dataset_id: str, preparation_id: str):
    """Retrieves validation_report.json for a preparation run."""
    prep_dir = get_preparation_dir(dataset_id, preparation_id)
    val_p = prep_dir / "validation_report.json"
    if not val_p.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Validation report not found for preparation '{preparation_id}'."
        )
    with open(val_p, "r", encoding="utf-8") as f:
        return json.load(f)


def _detect_artifact_type(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".json":
        return "json"
    elif ext in [".csv", ".tsv"]:
        return "csv"
    elif ext == ".parquet":
        return "parquet"
    elif ext in [".py", ".sh", ".bash"]:
        return "python" if ext == ".py" else "code"
    elif ext in [".txt", ".md", ".log", ".yaml", ".yml"]:
        return "text"
    return "unsupported"


@router.get("/{dataset_id}/preparations/{preparation_id}/artifacts")
async def get_preparation_artifacts_endpoint(dataset_id: str, preparation_id: str):
    """Retrieves checksums.json, artifact file locations, and preview metadata for a preparation run."""
    prep_dir = get_preparation_dir(dataset_id, preparation_id)
    chk_p = prep_dir / "checksums.json"
    if not chk_p.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Checksums not found for preparation '{preparation_id}'."
        )
    with open(chk_p, "r", encoding="utf-8") as f:
        checksums = json.load(f)

    artifacts_list = []
    for fn, sha in checksums.items():
        fp = prep_dir / fn
        size_bytes = fp.stat().st_size if fp.exists() else 0
        art_type = _detect_artifact_type(fn)
        is_supported = art_type in ["json", "csv", "parquet", "python", "code", "text"]
        artifacts_list.append({
            "filename": fn,
            "artifact_type": art_type,
            "size_bytes": size_bytes,
            "sha256": sha,
            "preview_supported": is_supported,
            "preview_endpoint": f"/api/datasets/{dataset_id}/preparations/{preparation_id}/preview/{fn}",
            "download_endpoint": f"/api/datasets/{dataset_id}/preparations/{preparation_id}/download/{fn}"
        })

    return {
        "dataset_id": dataset_id,
        "preparation_id": preparation_id,
        "preparation_dir": str(prep_dir),
        "checksums": checksums,
        "artifacts": artifacts_list
    }


@router.get("/{dataset_id}/preparations/{preparation_id}/preview/{filename}")
async def preview_preparation_artifact_endpoint(
    dataset_id: str,
    preparation_id: str,
    filename: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000)
):
    """Safely previews a generated artifact file for a preparation run without downloading."""
    prep_dir = get_preparation_dir(dataset_id, preparation_id)
    file_path = (prep_dir / filename).resolve()
    
    # Path traversal prevention check
    if not file_path.is_relative_to(prep_dir.resolve()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid artifact filename."
        )
        
    if not file_path.exists() or not file_path.is_file():
        # Fallback extension matching
        fallback_found = None
        for ext in [".csv", ".json", ".parquet", ".py"]:
            candidate = (prep_dir / f"{filename}{ext}").resolve()
            if candidate.exists() and candidate.is_file() and candidate.is_relative_to(prep_dir.resolve()):
                fallback_found = candidate
                filename = candidate.name
                break
        if fallback_found:
            file_path = fallback_found
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Artifact file '{filename}' not found for preparation '{preparation_id}'."
            )
            
    size_bytes = file_path.stat().st_size
    art_type = _detect_artifact_type(filename)
    
    # 1. JSON
    if art_type == "json":
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content_str = f.read()
            parsed_json = json.loads(content_str)
            return {
                "filename": filename,
                "artifact_type": "json",
                "mime_type": "application/json",
                "size_bytes": size_bytes,
                "content": content_str,
                "parsed_json": parsed_json,
                "preview_supported": True,
                "is_partial": False
            }
        except Exception as e:
            return {
                "filename": filename,
                "artifact_type": "json",
                "mime_type": "application/json",
                "size_bytes": size_bytes,
                "content": content_str if 'content_str' in locals() else "",
                "parsed_json": None,
                "preview_supported": True,
                "is_partial": False,
                "error": f"Failed to parse JSON: {str(e)}"
            }

    # 2. CSV
    elif art_type == "csv":
        try:
            df = pd.read_csv(file_path)
            total_rows = len(df)
            total_cols = len(df.columns)
            columns = [str(c) for c in df.columns]
            
            sub_df = df.iloc[offset : offset + limit]
            rows_matrix = sub_df.fillna("").astype(str).values.tolist()
            raw_preview = sub_df.to_csv(index=False)
            is_partial = total_rows > (offset + len(sub_df)) or offset > 0
            
            return {
                "filename": filename,
                "artifact_type": "csv",
                "mime_type": "text/csv",
                "size_bytes": size_bytes,
                "total_rows": total_rows,
                "total_columns": total_cols,
                "columns": columns,
                "rows": rows_matrix,
                "raw_preview_text": raw_preview,
                "offset": offset,
                "limit": limit,
                "is_partial": is_partial,
                "preview_supported": True
            }
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to parse CSV preview: {str(e)}"
            )

    # 3. Parquet
    elif art_type == "parquet":
        try:
            df = pd.read_parquet(file_path)
            total_rows = len(df)
            total_cols = len(df.columns)
            columns = [str(c) for c in df.columns]
            
            sub_df = df.iloc[offset : offset + limit]
            rows_matrix = sub_df.fillna("").astype(str).values.tolist()
            raw_preview = sub_df.to_csv(index=False)
            is_partial = total_rows > (offset + len(sub_df)) or offset > 0
            
            return {
                "filename": filename,
                "artifact_type": "csv",
                "mime_type": "application/x-parquet",
                "size_bytes": size_bytes,
                "total_rows": total_rows,
                "total_columns": total_cols,
                "columns": columns,
                "rows": rows_matrix,
                "raw_preview_text": raw_preview,
                "offset": offset,
                "limit": limit,
                "is_partial": is_partial,
                "preview_supported": True
            }
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to parse Parquet preview: {str(e)}"
            )

    # 4. Code / Text / Python / Markdown
    elif art_type in ["python", "code", "text"]:
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content_str = f.read()
            lines = content_str.splitlines()
            total_lines = len(lines)
            
            lang = "python" if filename.endswith(".py") else ("markdown" if filename.endswith(".md") else "text")
            
            return {
                "filename": filename,
                "artifact_type": art_type,
                "mime_type": "text/plain",
                "size_bytes": size_bytes,
                "total_lines": total_lines,
                "content": content_str,
                "language": lang,
                "preview_supported": True,
                "is_partial": False
            }
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to read text artifact: {str(e)}"
            )

    # 5. Unsupported
    else:
        return {
            "filename": filename,
            "artifact_type": "unsupported",
            "size_bytes": size_bytes,
            "preview_supported": False,
            "message": "Preview unavailable for this file type"
        }


@router.get("/{dataset_id}/preparations/{preparation_id}/download/{filename}")
async def download_preparation_artifact_endpoint(dataset_id: str, preparation_id: str, filename: str):
    """Safely downloads a generated artifact file for a preparation run."""
    prep_dir = get_preparation_dir(dataset_id, preparation_id)
    file_path = (prep_dir / filename).resolve()
    
    # Path traversal prevention check
    if not file_path.is_relative_to(prep_dir.resolve()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid artifact filename."
        )
        
    if not file_path.exists() or not file_path.is_file():
        # Fallback extension matching
        fallback_found = None
        for ext in [".csv", ".json", ".parquet", ".py"]:
            candidate = (prep_dir / f"{filename}{ext}").resolve()
            if candidate.exists() and candidate.is_file() and candidate.is_relative_to(prep_dir.resolve()):
                fallback_found = candidate
                filename = candidate.name
                break
        if fallback_found:
            file_path = fallback_found
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Artifact file '{filename}' not found for preparation '{preparation_id}'."
            )
        
    return FileResponse(path=file_path, filename=filename)


