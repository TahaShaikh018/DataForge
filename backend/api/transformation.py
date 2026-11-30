import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, status, Query
from pydantic import BaseModel

from backend.config import METADATA_DIR, STORAGE_DIR
from backend.versioning.manager import load_version_dataframe
from backend.ml.config import MLPrepRequest, TargetTypeEnum
from backend.ml.target_analyzer import analyze_target, separate_features_and_target
from backend.ml.exclusion import analyze_feature_exclusions
from backend.ml.leakage import detect_leakage, check_cross_split_contamination
from backend.ml.splitting import split_data
from backend.ml.imbalance import analyze_target_imbalance
from backend.ml.artifact_manager import save_ml_prepared_artifacts
from backend.pipeline.builder import build_preprocessing_pipeline
from backend.pipeline.executor import fit_and_transform_pipeline
from backend.pipeline.exporter import generate_pipeline_manifest, generate_standalone_python_script

router = APIRouter(prefix="/api/datasets", tags=["ml_transformation"])

@router.post("/{dataset_id}/ml/leakage-check")
async def scan_dataset_leakage(
    dataset_id: str,
    target_column: str = Query(..., description="Target column name"),
    version_id: Optional[str] = None
):
    try:
        df, ver = load_version_dataframe(dataset_id, version_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to load dataset: {str(e)}")

    if target_column not in df.columns:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Target column '{target_column}' does not exist in dataset.")

    X, y = separate_features_and_target(df, target_column)
    report = detect_leakage(X, y)
    return report.model_dump()

@router.post("/{dataset_id}/ml/prep")
async def prepare_ml_dataset(
    dataset_id: str,
    req: MLPrepRequest,
    version_id: Optional[str] = None
):
    # 1. Load dataset
    try:
        df, parent_ver = load_version_dataframe(dataset_id, version_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to load dataset: {str(e)}")

    # 2. Target validation & early separation
    try:
        target_analysis = analyze_target(df, req.target_column)
        X_raw, y_raw = separate_features_and_target(df, req.target_column)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    # Load stored schema profile if available
    schema_info = None
    meta_path = METADATA_DIR / f"{dataset_id}.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            profile_data = json.load(f)
            schema_info = profile_data.get("schema_intelligence")

    # 3. Feature exclusion analysis
    exclusion_report = analyze_feature_exclusions(
        X_raw,
        user_excluded_columns=req.excluded_columns,
        schema_info=schema_info
    )

    X_filtered = X_raw[exclusion_report.retained_features].copy()

    # 4. Leakage detection
    leakage_report = detect_leakage(
        X_filtered,
        y_raw,
        timestamp_column=req.timestamp_column
    )

    # 5. Target-aware Data Splitting
    try:
        X_tr, X_va, X_te, y_tr, y_va, y_te, split_meta = split_data(
            X=X_filtered,
            y=y_raw,
            strategy=req.split_strategy,
            ratios=req.split_ratios,
            seed=req.random_seed,
            group_column=req.group_column,
            timestamp_column=req.timestamp_column
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    # 6. Build & Execute Preprocessing Pipeline (FIT ONLY ON X_train)
    pipeline_steps = build_preprocessing_pipeline(
        retained_features=exclusion_report.retained_features,
        config=req.transformations
    )

    X_tr_trans, X_va_trans, X_te_trans, fitted_steps, fitted_params, feature_lineage = fit_and_transform_pipeline(
        steps=pipeline_steps,
        X_train=X_tr,
        X_val=X_va,
        X_test=X_te
    )

    # 7. Re-attach target y to transformed feature matrices
    train_df = X_tr_trans.copy()
    train_df[req.target_column] = y_tr.values

    val_df = None
    if X_va_trans is not None and y_va is not None:
        val_df = X_va_trans.copy()
        val_df[req.target_column] = y_va.values

    test_df = X_te_trans.copy()
    test_df[req.target_column] = y_te.values

    # 8. Check cross-split contamination
    contamination_info = check_cross_split_contamination(X_tr_trans, X_te_trans)

    # 9. Target distribution & imbalance analysis
    distribution_analysis = analyze_target_imbalance(y_tr, y_va, y_te)

    # 10. Generate pipeline manifest & standalone Python script
    excluded_cols_dicts = [e.model_dump() for e in exclusion_report.excluded_features]
    
    manifest_dict = generate_pipeline_manifest(
        dataset_id=dataset_id,
        dataset_version="pending",
        parent_version=parent_ver.version_id,
        random_seed=req.random_seed,
        target_info=target_analysis.model_dump(),
        split_info=split_meta.model_dump(),
        feature_columns=list(X_tr_trans.columns),
        excluded_columns=excluded_cols_dicts,
        steps=fitted_steps,
        fitted_parameters=fitted_params,
        feature_lineage=feature_lineage,
        leakage_report=leakage_report.model_dump()
    )

    python_script_code = generate_standalone_python_script(manifest_dict)

    # 11. Save artifacts & commit new dataset version
    artifact_meta = save_ml_prepared_artifacts(
        dataset_id=dataset_id,
        parent_version_id=parent_ver.version_id,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        pipeline_manifest=manifest_dict,
        python_pipeline_code=python_script_code
    )

    # Enforce non-zero output and non-zero fitted steps before declaring success
    if train_df.empty or len(fitted_steps) == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Pipeline execution failed: Train set has {len(train_df)} rows and {len(fitted_steps)} fitted steps."
        )

    split_summary_dict = split_meta.model_dump()
    split_summary_dict["train_shape"] = split_meta.shapes.get("train", [0, 0])
    split_summary_dict["val_shape"] = split_meta.shapes.get("val", [0, 0])
    split_summary_dict["test_shape"] = split_meta.shapes.get("test", [0, 0])
    split_summary_dict["train_rows"] = split_meta.shapes.get("train", [0, 0])[0]
    split_summary_dict["val_rows"] = split_meta.shapes.get("val", [0, 0])[0]
    split_summary_dict["test_rows"] = split_meta.shapes.get("test", [0, 0])[0]

    manifest_dict["pipeline_steps"] = [s.model_dump() if hasattr(s, "model_dump") else s for s in fitted_steps]

    return {
        "status": "SUCCESS",
        "dataset_id": dataset_id,
        "input_version_id": parent_ver.version_id,
        "source_version_id": parent_ver.version_id,
        "preparation_id": artifact_meta["preparation_id"],
        "new_version_id": None,  # Deprecated - preparation outputs are preparation artifacts, not dataset versions
        "target_analysis": target_analysis.model_dump(),
        "split_summary": split_summary_dict,
        "exclusion_report": exclusion_report.model_dump(),
        "leakage_report": leakage_report.model_dump(),
        "cross_split_contamination": contamination_info,
        "distribution_analysis": distribution_analysis,
        "artifacts": artifact_meta,
        "pipeline_manifest": manifest_dict
    }

@router.get("/{dataset_id}/ml/pipeline")
async def get_ml_pipeline(
    dataset_id: str,
    version_id: Optional[str] = None
):
    # Find matching pipeline JSON manifest
    manifest_files = list(METADATA_DIR.glob(f"{dataset_id}_*_pipeline.json"))
    if not manifest_files:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No ML pipeline manifest found for dataset.")

    latest_manifest = sorted(manifest_files)[-1]
    with open(latest_manifest, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    return manifest_data
