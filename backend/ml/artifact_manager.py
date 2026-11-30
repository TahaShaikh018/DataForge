import uuid
import json
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import pandas as pd
from backend.config import METADATA_DIR
from backend.prep.storage import get_preparation_dir

def save_ml_prepared_artifacts(
    dataset_id: str,
    parent_version_id: str,
    train_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame],
    test_df: pd.DataFrame,
    pipeline_manifest: Dict[str, Any],
    python_pipeline_code: str,
    prep_id: Optional[str] = None
) -> Dict[str, Any]:
    """Safely saves ML dataset splits (train, val, test) and pipeline artifacts into preparation storage without modifying dataset version lineage."""
    if not prep_id:
        prep_id = f"prep_{uuid.uuid4().hex[:12]}"

    # Save under preparations namespace
    artifact_dir = get_preparation_dir(dataset_id, prep_id)

    # Save CSVs
    train_path = artifact_dir / "prepared_train.csv"
    test_path = artifact_dir / "prepared_test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    val_path_str = None
    if val_df is not None:
        val_path = artifact_dir / "prepared_val.csv"
        val_df.to_csv(val_path, index=False)
        val_path_str = str(val_path)

    # Save pipeline manifest & Python script in prep directory and metadata
    manifest_path = artifact_dir / "pipeline.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(pipeline_manifest, f, indent=2)

    # Secondary metadata file for backward compatibility API lookups
    legacy_manifest_path = METADATA_DIR / f"{dataset_id}_{parent_version_id}_pipeline.json"
    with open(legacy_manifest_path, "w", encoding="utf-8") as f:
        json.dump(pipeline_manifest, f, indent=2)

    script_path = artifact_dir / "preprocessing_pipeline.py"
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(python_pipeline_code)

    return {
        "dataset_id": dataset_id,
        "preparation_id": prep_id,
        "source_version_id": parent_version_id,
        "new_version_id": None,  # Deprecated - dataset versions are complete datasets only
        "prepared_train_path": str(train_path),
        "prepared_val_path": val_path_str,
        "prepared_test_path": str(test_path),
        "pipeline_manifest_path": str(manifest_path),
        "python_pipeline_script_path": str(script_path)
    }

