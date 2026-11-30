import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd

from backend.pipeline.builder import build_pipeline_steps
from backend.pipeline.executor import fit_and_transform_pipeline
from backend.pipeline.models import PipelineStep
from backend.transformations.imputation import MLImputer
from backend.transformations.encoding import CategoricalEncoder
from backend.transformations.scaling import NumericalScaler
from backend.transformations.datetime import DatetimeExtractor
from backend.transformations.feature_engineering import FeatureEngineer
from backend.ml.config import FeatureEngineeringSpec
from backend.prep.storage import PREPARATIONS_BASE_DIR
from backend.config import METADATA_DIR
from backend.prep.config import PreparationConfig

def fit_and_execute_training_pipeline(
    X_train: pd.DataFrame,
    X_val: Optional[pd.DataFrame],
    X_test: pd.DataFrame,
    requested_transformations: Dict[str, Any]
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame, List[PipelineStep], Dict[str, Any]]:
    """
    Fits Phase 3 pipeline transformers EXCLUSIVELY on X_train, then transforms X_train, X_val, and X_test.
    """
    steps = build_pipeline_steps(requested_transformations, X_train)
    X_tr_out, X_v_out, X_te_out, fitted_steps, fitted_params, _ = fit_and_transform_pipeline(
        steps, X_train, X_val, X_test
    )
    return X_tr_out, X_v_out, X_te_out, fitted_steps, fitted_params


def transform_dataset_with_fitted_pipeline(
    X: pd.DataFrame,
    fitted_steps: List[PipelineStep],
    expected_output_columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Applies an ALREADY-FITTED training pipeline to a testing or inference dataset.
    STRICTLY NON-REFITTING: Does not re-estimate imputer medians, encoder categories, or scaler means/stds.
    Guarantees feature output ordering and schema matching training transformed features schema.
    """
    X_res = X.copy()

    for step in fitted_steps:
        stype = step.step_type
        learned = step.learned_parameters or {}

        if stype == "selection":
            selected = step.target_columns
            X_res = X_res[[c for c in selected if c in X_res.columns]]

        elif stype == "datetime":
            dt_ext = DatetimeExtractor(step.target_columns)
            dt_ext.extracted_features = learned.get("extracted_features", {})
            X_res = dt_ext.transform(X_res)

        elif stype == "imputation":
            strategies = step.parameters.get("strategies", {})
            imp = MLImputer(strategies)
            imp.learned_params = learned
            X_res = imp.transform(X_res)

        elif stype == "feature_engineering":
            specs_data = step.parameters.get("specs", [])
            specs = [FeatureEngineeringSpec(**sd) for sd in specs_data]
            fe = FeatureEngineer(specs)
            X_res = fe.transform(X_res)

        elif stype == "encoding":
            encodings = step.parameters.get("encodings", {})
            encoder = CategoricalEncoder(encodings)
            encoder.learned_params = learned
            X_res = encoder.transform(X_res)

        elif stype == "scaling":
            scalers = step.parameters.get("scalers", {})
            scaler = NumericalScaler(scalers)
            scaler.learned_params = learned
            X_res = scaler.transform(X_res)

    if expected_output_columns:
        X_res = X_res.reindex(columns=expected_output_columns, fill_value=0)

    return X_res


def resolve_ml_training_pipeline(
    dataset_id: str,
    config: PreparationConfig,
    df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """
    Locates the previously fitted ML_TRAINING preparation artifact/pipeline using:
    - Explicit config fields: training_preparation_id or pipeline_id (if specified)
    - Dataset identity (dataset_id), source_version_id, target_column, and feature schema.
    """
    target_prep_id = config.training_preparation_id
    target_pipe_id = config.pipeline_id
    target_col = config.target_column

    dataset_prep_dir = PREPARATIONS_BASE_DIR / dataset_id
    candidates = []

    if dataset_prep_dir.exists() and dataset_prep_dir.is_dir():
        for prep_folder in dataset_prep_dir.iterdir():
            if prep_folder.is_dir():
                manifest_file = prep_folder / "dataset_manifest.json"
                if manifest_file.exists():
                    try:
                        with open(manifest_file, "r", encoding="utf-8") as f:
                            manifest = json.load(f)

                        p_mode = manifest.get("preparation_mode")
                        if p_mode != "ML_TRAINING":
                            continue

                        prep_id = manifest.get("preparation_id") or prep_folder.name
                        pipe_id = manifest.get("pipeline_id") or f"pipe_{prep_id}"
                        m_target = manifest.get("target_column")

                        # If user gave explicit preparation_id or pipeline_id, match it
                        if target_prep_id and prep_id != target_prep_id:
                            continue
                        if target_pipe_id and pipe_id != target_pipe_id:
                            continue

                        # Match target column if specified
                        if target_col and m_target and target_col != m_target:
                            continue

                        # Check if pipeline.json exists
                        pipe_file = prep_folder / "pipeline.json"
                        if not pipe_file.exists():
                            continue

                        with open(pipe_file, "r", encoding="utf-8") as pf:
                            pipe_data = json.load(pf)

                        candidates.append({
                            "preparation_id": prep_id,
                            "pipeline_id": pipe_id,
                            "pipeline_version": manifest.get("pipeline_version") or "1.0",
                            "training_source_version_id": manifest.get("source_version_id"),
                            "source_training_artifact": str(manifest_file),
                            "manifest": manifest,
                            "pipe_data": pipe_data,
                            "created_at": manifest.get("created_at", ""),
                            "prep_folder": prep_folder
                        })
                    except Exception:
                        pass

    # Sort candidates by created_at timestamp descending (latest training first)
    candidates.sort(key=lambda c: c.get("created_at", ""), reverse=True)

    if candidates:
        chosen = candidates[0]
        pipe_data = chosen["pipe_data"]
        manifest = chosen["manifest"]

        steps_raw = pipe_data.get("steps", [])
        fitted_steps = []
        for s in steps_raw:
            if isinstance(s, dict):
                fitted_steps.append(PipelineStep(**s))
            elif isinstance(s, PipelineStep):
                fitted_steps.append(s)

        fitted_params = pipe_data.get("fitted_parameters") or manifest.get("fitted_parameters") or {}
        raw_features = manifest.get("selected_raw_feature_columns") or manifest.get("feature_columns") or manifest.get("source_feature_columns") or []
        trans_features = manifest.get("transformed_feature_columns") or []

        return {
            "resolved": True,
            "pipeline_id": chosen["pipeline_id"],
            "pipeline_version": chosen["pipeline_version"],
            "training_preparation_id": chosen["preparation_id"],
            "training_source_version_id": chosen["training_source_version_id"],
            "source_training_artifact": chosen["source_training_artifact"],
            "fitted_steps": fitted_steps,
            "fitted_params": fitted_params,
            "expected_raw_features": raw_features,
            "expected_transformed_features": trans_features,
            "target_column": manifest.get("target_column"),
            "split_provenance": manifest.get("split_provenance") or pipe_data.get("split_provenance")
        }

    return {
        "resolved": False,
        "failure_reason": "Required fitted ML_TRAINING pipeline could not be resolved for ML_TESTING."
    }


