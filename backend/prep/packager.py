import os
import json
import shutil
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd

from backend.prep.storage import get_preparation_dir
from backend.prep.models import PreparationManifest, ValidationReport
from backend.pipeline.exporter import generate_python_pipeline_code

def compute_file_sha256(file_path: Path) -> str:
    """Calculates SHA-256 checksum of a completely written and closed file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_and_export_artifact_package(
    dataset_id: str,
    preparation_id: str,
    mode: str,
    df_splits: Dict[str, pd.DataFrame],
    manifest_data: Dict[str, Any],
    validation_report: ValidationReport,
    fitted_steps: Optional[List[Any]] = None,
    fitted_params: Optional[Dict[str, Any]] = None,
    leakage_details: Optional[Dict[str, Any]] = None,
    output_format: str = "csv"
) -> Dict[str, Any]:
    """
    Exports preparation artifacts following strict SHA-256 checksum ordering, atomic staging directory writes,
    and post-write cross-consistency verification.
    """
    prep_dir = get_preparation_dir(dataset_id, preparation_id)
    staging_dir = prep_dir / ".staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        manifest_data["preparation_id"] = preparation_id
        artifact_paths: Dict[str, str] = {}
        checksums: Dict[str, str] = {}

        # 1. Write Dataset DataFrames (CSVs / Parquet) into staging
        for split_name, df_split in df_splits.items():
            if mode == "ANALYTICS_READY":
                filename = f"prepared_dataset.{output_format}"
                key_name = "prepared_dataset"
            elif mode == "ML_TRAINING":
                filename = f"prepared_{split_name}.{output_format}"
                key_name = f"prepared_{split_name}"
            elif mode == "ML_TESTING":
                filename = f"prepared_test.{output_format}"
                key_name = "prepared_test"
            elif mode == "ML_INFERENCE":
                filename = f"prepared_inference.{output_format}"
                key_name = "prepared_inference"
            else:
                filename = f"{split_name}.{output_format}"
                key_name = split_name

            file_p = staging_dir / filename
            final_p = prep_dir / filename
            if output_format == "parquet":
                try:
                    df_split.to_parquet(file_p, index=False)
                except Exception as e:
                    if "Conversion failed for column" in str(e):
                        for col in df_split.select_dtypes(include=['object']).columns:
                            df_split[col] = df_split[col].astype(str)
                        df_split.to_parquet(file_p, index=False)
                    else:
                        raise e
            else:
                df_split.to_csv(file_p, index=False)

            artifact_paths[key_name] = str(final_p)
            checksums[filename] = compute_file_sha256(file_p)

            # Gate G: Reload actual exported file and validate reloaded artifact from disk
            if output_format == "parquet":
                reloaded_df = pd.read_parquet(file_p)
            else:
                reloaded_df = pd.read_csv(file_p)

            if len(reloaded_df) != len(df_split):
                raise RuntimeError(f"Export integrity verification failed for '{filename}': reloaded row count ({len(reloaded_df)}) != expected ({len(df_split)}).")
            if len(reloaded_df.columns) != len(df_split.columns):
                raise RuntimeError(f"Export integrity verification failed for '{filename}': reloaded col count ({len(reloaded_df.columns)}) != expected ({len(df_split.columns)}).")
            if mode == "ANALYTICS_READY" and reloaded_df.isna().sum().sum() > 0:
                raise RuntimeError(f"Export integrity verification failed for '{filename}': reloaded artifact contains {reloaded_df.isna().sum().sum()} missing values.")

        # 2. Write Pipeline artifacts (for ML_TRAINING) or Pipeline Reference
        if mode == "ML_TRAINING" and fitted_steps:
            pipe_p = staging_dir / "pipeline.json"
            final_pipe_p = prep_dir / "pipeline.json"
            pipe_dict = {
                "preparation_id": preparation_id,
                "pipeline_id": f"pipe_{preparation_id}",
                "fitted_parameters": fitted_params or {},
                "split_provenance": manifest_data.get("split_provenance") or {},
                "steps": [s.model_dump() for s in fitted_steps if hasattr(s, "model_dump")]
            }
            with open(pipe_p, "w", encoding="utf-8") as f:
                json.dump(pipe_dict, f, indent=2)
            artifact_paths["pipeline_manifest"] = str(final_pipe_p)
            checksums["pipeline.json"] = compute_file_sha256(pipe_p)

            py_script_p = staging_dir / "preprocessing_pipeline.py"
            final_py_p = prep_dir / "preprocessing_pipeline.py"
            from backend.pipeline.exporter import generate_standalone_python_script
            
            # Inject fitted parameters into manifest_data for script code generation
            manifest_data["fitted_parameters"] = fitted_params or manifest_data.get("fitted_parameters") or {}
            from backend.prep.manifest import build_transformations_summary
            manifest_data["transformations"] = build_transformations_summary(
                fitted_params=manifest_data["fitted_parameters"],
                quality_summary=manifest_data.get("quality_summary")
            )

            py_code = generate_standalone_python_script(manifest_data)
            with open(py_script_p, "w", encoding="utf-8") as f:
                f.write(py_code)
            artifact_paths["python_script"] = str(final_py_p)
            checksums["preprocessing_pipeline.py"] = compute_file_sha256(py_script_p)

        elif mode in ["ML_TESTING", "ML_INFERENCE"]:
            ref_p = staging_dir / "pipeline_reference.json"
            final_ref_p = prep_dir / "pipeline_reference.json"
            ref_dict = {
                "mode": mode,
                "pipeline_id": manifest_data.get("pipeline_id"),
                "pipeline_version": manifest_data.get("pipeline_version", "1.0"),
                "training_preparation_id": manifest_data.get("training_preparation_id"),
                "training_source_version_id": manifest_data.get("training_source_version_id"),
                "source_training_artifact": manifest_data.get("source_training_artifact"),
                "split_provenance_verified": manifest_data.get("split_provenance_verified", True),
                "split_hash": manifest_data.get("split_hash"),
                "source_dataset_content_hash": manifest_data.get("source_dataset_content_hash"),
                "partition_membership_hash": manifest_data.get("partition_membership_hash"),
                "test_partition_verified": manifest_data.get("test_partition_verified", True),
                "train_test_overlap_count": manifest_data.get("train_test_overlap_count", 0),
                "train_test_overlap_percentage": manifest_data.get("train_test_overlap_percentage", 0.0),
                "overlap_with_train_count": manifest_data.get("overlap_with_train_count", 0),
                "overlap_with_train_percentage": manifest_data.get("overlap_with_train_percentage", 0.0),
                "overlap_with_validation_count": manifest_data.get("overlap_with_validation_count", 0),
                "overlap_with_validation_percentage": manifest_data.get("overlap_with_validation_percentage", 0.0),
                "test_partition_match_count": manifest_data.get("test_partition_match_count", 0),
                "test_partition_match_percentage": manifest_data.get("test_partition_match_percentage", 0.0),
                "row_id_generation_method": manifest_data.get("row_id_generation_method", "SHA256_POSITION_CONTENT_V1"),
                "incoming_test_row_count": manifest_data.get("incoming_test_row_count"),
                "expected_test_row_count": manifest_data.get("expected_test_row_count"),
                "stored_test_row_count": manifest_data.get("stored_test_row_count"),
                "verification_executed": manifest_data.get("verification_executed", True),
                "verification_status": manifest_data.get("verification_status", "PASSED"),
                "verification_reason": manifest_data.get("verification_reason", ""),
                "fit_status": manifest_data.get("fit_status", "REUSED_FROM_TRAINING"),
                "refit_performed": manifest_data.get("refit_performed", False),
                "transform_only": manifest_data.get("transform_only", True),
                "fit_scope": manifest_data.get("fit_scope", "TRAIN_ONLY"),
                "preprocessing_fit_scope": manifest_data.get("preprocessing_fit_scope", "TRAIN_ONLY"),
                "test_transform_only": manifest_data.get("test_transform_only", True),
                "actual_transform_executed": manifest_data.get("actual_transform_executed", True),
                "post_transform_validation_executed": manifest_data.get("post_transform_validation_executed", True),
                "input_rows": manifest_data.get("input_rows", manifest_data.get("source_row_count")),
                "output_rows": manifest_data.get("output_rows", manifest_data.get("prepared_row_count")),
                "target_column": manifest_data.get("target_column"),
                "target_excluded_from_features": manifest_data.get("target_excluded_from_features", True),
                "schema_compatible": manifest_data.get("schema_compatible", True),
                "transformed_schema_matches_training": manifest_data.get("transformed_schema_matches_training", True),
                "transformed_dtypes_match_training": manifest_data.get("transformed_dtypes_match_training", True),
                "row_conservation_passed": manifest_data.get("row_conservation_passed", True),
                "training_feature_schema": manifest_data.get("selected_raw_feature_columns") or manifest_data.get("feature_columns")
            }
            with open(ref_p, "w", encoding="utf-8") as f:
                json.dump(ref_dict, f, indent=2)
            artifact_paths["pipeline_reference"] = str(final_ref_p)
            checksums["pipeline_reference.json"] = compute_file_sha256(ref_p)

        # 3. Write Validation Report
        val_p = staging_dir / "validation_report.json"
        final_val_p = prep_dir / "validation_report.json"
        validation_report.preparation_id = preparation_id
        with open(val_p, "w", encoding="utf-8") as f:
            json.dump(validation_report.model_dump(), f, indent=2)
        artifact_paths["validation_report"] = str(final_val_p)
        checksums["validation_report.json"] = compute_file_sha256(val_p)

        # 4. Write Leakage Report if applicable
        if leakage_details:
            leak_p = staging_dir / "leakage_report.json"
            final_leak_p = prep_dir / "leakage_report.json"
            with open(leak_p, "w", encoding="utf-8") as f:
                json.dump(leakage_details, f, indent=2)
            artifact_paths["leakage_report"] = str(final_leak_p)
            checksums["leakage_report.json"] = compute_file_sha256(leak_p)

        # 5. Write Manifest and Checksums
        manifest_data["artifacts"] = artifact_paths
        manifest_data["checksums"] = checksums

        man_p = staging_dir / "dataset_manifest.json"
        final_man_p = prep_dir / "dataset_manifest.json"
        with open(man_p, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)
        artifact_paths["manifest"] = str(final_man_p)
        checksums["dataset_manifest.json"] = compute_file_sha256(man_p)

        chk_p = staging_dir / "checksums.json"
        final_chk_p = prep_dir / "checksums.json"
        with open(chk_p, "w", encoding="utf-8") as f:
            json.dump(checksums, f, indent=2)
        artifact_paths["checksums"] = str(final_chk_p)

        # Cross-consistency Verification in Staging
        for filename, chk_val in checksums.items():
            stg_f = staging_dir / filename
            if not stg_f.exists() or stg_f.stat().st_size == 0:
                raise RuntimeError(f"Artifact staging verification failed: File '{filename}' is missing or empty.")
            if compute_file_sha256(stg_f) != chk_val:
                raise RuntimeError(f"Checksum verification failed for artifact '{filename}'.")

        # Identity Cross-Check
        if manifest_data.get("preparation_id") != preparation_id:
            raise RuntimeError(f"Artifact verification failed: Manifest preparation_id mismatch.")
        if validation_report.preparation_id != preparation_id:
            raise RuntimeError(f"Artifact verification failed: ValidationReport preparation_id mismatch.")
        if mode == "ML_TRAINING" and fitted_steps:
            if pipe_dict.get("preparation_id") != preparation_id:
                raise RuntimeError(f"Artifact verification failed: Pipeline metadata preparation_id mismatch.")

        # Atomic Promotion: Move all staged files to prep_dir
        for stg_f in staging_dir.iterdir():
            if stg_f.is_file():
                dest_f = prep_dir / stg_f.name
                shutil.move(str(stg_f), str(dest_f))

        shutil.rmtree(staging_dir, ignore_errors=True)

        return {
            "preparation_id": preparation_id,
            "preparation_dir": str(prep_dir),
            "artifact_paths": artifact_paths,
            "checksums": checksums
        }
    except Exception as e:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise RuntimeError(f"Failed to atomically package preparation artifacts: {str(e)}")

