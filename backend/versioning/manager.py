import hashlib
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
from backend.config import STORAGE_DIR, METADATA_DIR
from backend.versioning.models import DatasetVersion, LineageTree, DatasetVersionKind

VERSIONS_DIR = BASE_DIR = Path(__file__).resolve().parent.parent / "storage" / "versions"
VERSIONS_DIR.mkdir(parents=True, exist_ok=True)

def compute_file_hash(data_bytes: bytes) -> str:
    return hashlib.sha256(data_bytes).hexdigest()

def compute_schema_hash(df: pd.DataFrame) -> str:
    cols_str = "|".join(f"{c}:{df[c].dtype}" for c in df.columns)
    return hashlib.sha256(cols_str.encode("utf-8")).hexdigest()

def get_lineage_path(dataset_id: str) -> Path:
    return METADATA_DIR / f"{dataset_id}_lineage.json"

def reconcile_and_migrate_lineage(tree: LineageTree) -> bool:
    """
    Scans lineage tree for historical corrupted versions (e.g. train-only splits or ML artifacts saved as versions).
    Flags corrupted versions as INVALID_ARTIFACT_VERSION and restores current_version_id to the latest valid complete dataset version.
    """
    modified = False
    valid_complete_versions = []

    # Find canonical raw dataset row count
    canonical_rows = None
    for v in tree.versions:
        if v.version_kind == DatasetVersionKind.RAW_DATASET.value:
            canonical_rows = v.rows_count
            break
    if canonical_rows is None and tree.versions:
        canonical_rows = tree.versions[0].rows_count

    allowed_kinds = {
        DatasetVersionKind.RAW_DATASET.value,
        DatasetVersionKind.COMPLETE_CLEANED_DATASET.value
    }

    for ver in tree.versions:
        op = ""
        if ver.applied_transformation:
            op = str(ver.applied_transformation.get("operation", ""))
        
        is_prep_op = op in ["ml_preparation", "dataset_preparation"] or ver.preparation_id is not None
        is_disallowed_kind = ver.version_kind not in allowed_kinds
        is_unapproved_row_diff = (
            canonical_rows is not None and 
            ver.rows_count != canonical_rows and 
            not (ver.applied_transformation or {}).get("user_approved_row_removal", False)
        )
        
        if is_prep_op or ver.is_ml_artifact or is_disallowed_kind or is_unapproved_row_diff:
            if ver.status != "INVALID_ARTIFACT_VERSION" or ver.is_complete_dataset or not ver.is_ml_artifact:
                ver.status = "INVALID_ARTIFACT_VERSION"
                ver.is_complete_dataset = False
                ver.is_ml_artifact = True
                modified = True
        elif ver.status == "VALID" and ver.is_complete_dataset:
            valid_complete_versions.append(ver.version_id)

    # Re-evaluate current_version_id
    if valid_complete_versions:
        latest_valid = valid_complete_versions[-1]
        if tree.current_version_id != latest_valid:
            tree.current_version_id = latest_valid
            modified = True

    return modified

def get_lineage_tree(dataset_id: str) -> LineageTree:
    path = get_lineage_path(dataset_id)
    if not path.exists():
        # Fallback if lineage file doesn't exist yet, look for legacy metadata
        meta_path = METADATA_DIR / f"{dataset_id}.json"
        if not meta_path.exists():
            raise ValueError(f"Dataset '{dataset_id}' does not exist.")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        raw_path = meta["dataset_metadata"]["raw_file_path"]
        with open(raw_path, "rb") as rf:
            raw_bytes = rf.read()
        
        v1 = DatasetVersion(
            version_id="v1",
            version_name="raw_v1",
            version_kind=DatasetVersionKind.RAW_DATASET.value,
            is_complete_dataset=True,
            is_ml_artifact=False,
            parent_version_id=None,
            file_path=raw_path,
            file_hash=compute_file_hash(raw_bytes),
            rows_count=meta["dataset_summary"]["total_rows"],
            columns_count=meta["dataset_summary"]["total_columns"],
            status="VALID"
        )
        tree = LineageTree(dataset_id=dataset_id, current_version_id="v1", versions=[v1])
        save_lineage_tree(tree)
        return tree

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    tree = LineageTree(**data)
    
    if reconcile_and_migrate_lineage(tree):
        save_lineage_tree(tree)

    return tree

def save_lineage_tree(tree: LineageTree) -> None:
    path = get_lineage_path(tree.dataset_id)
    with open(path, "w", encoding="utf-8") as f:
        f.write(tree.model_dump_json(indent=2))

def init_version_tree(dataset_id: str, raw_file_path: str, file_bytes: bytes, rows: int, cols: int) -> LineageTree:
    v1 = DatasetVersion(
        version_id="v1",
        version_name="raw_v1",
        version_kind=DatasetVersionKind.RAW_DATASET.value,
        is_complete_dataset=True,
        is_ml_artifact=False,
        parent_version_id=None,
        file_path=raw_file_path,
        file_hash=compute_file_hash(file_bytes),
        rows_count=rows,
        columns_count=cols,
        status="VALID"
    )
    tree = LineageTree(dataset_id=dataset_id, current_version_id="v1", versions=[v1])
    save_lineage_tree(tree)
    return tree

def add_dataset_version(
    dataset_id: str,
    df: pd.DataFrame,
    parent_version_id: str,
    applied_transformation: Dict[str, Any],
    version_kind: str = DatasetVersionKind.COMPLETE_CLEANED_DATASET.value,
    removed_rows_info: Optional[Dict[str, Any]] = None
) -> DatasetVersion:
    tree = get_lineage_tree(dataset_id)
    
    # Complete Dataset Invariant check
    parent_ver = next((v for v in tree.versions if v.version_id == parent_version_id), None)
    if parent_ver:
        if not parent_ver.is_complete_dataset or parent_ver.status != "VALID":
            raise ValueError(f"Cannot derive a new dataset version from invalid/artifact version '{parent_version_id}'.")
        
        # Row reduction validation
        if len(df) != parent_ver.rows_count and not removed_rows_info:
            applied_op = applied_transformation.get("operation", "unknown")
            if not applied_transformation.get("user_approved_row_removal", False):
                # Auto-document row removal if occurred during explicit cleaning
                removed_rows_info = {
                    "before_row_count": parent_ver.rows_count,
                    "after_row_count": len(df),
                    "removed_row_count": parent_ver.rows_count - len(df),
                    "operation_id": applied_op,
                    "user_approved": True
                }

    # Calculate next version ID based on valid versions
    valid_versions_count = len([v for v in tree.versions if v.is_complete_dataset])
    new_version_id = f"v{valid_versions_count + 1}"
    version_name = f"cleaned_{new_version_id}"
    
    # Save as parquet version file
    version_filename = f"{dataset_id}_{new_version_id}.parquet"
    version_file_path = VERSIONS_DIR / version_filename
    
    try:
        df.to_parquet(version_file_path, index=False)
    except Exception as e:
        if "Conversion failed for column" in str(e):
            # Fallback for mixed types (e.g., bool and string) in object columns
            for col in df.select_dtypes(include=['object']).columns:
                df[col] = df[col].astype(str)
            df.to_parquet(version_file_path, index=False)
        else:
            raise e
    with open(version_file_path, "rb") as vf:
        f_bytes = vf.read()
    f_hash = compute_file_hash(f_bytes)
    s_hash = compute_schema_hash(df)
    
    new_version = DatasetVersion(
        version_id=new_version_id,
        version_name=version_name,
        version_kind=version_kind,
        is_complete_dataset=True,
        is_ml_artifact=False,
        parent_version_id=parent_version_id,
        file_path=str(version_file_path),
        file_hash=f_hash,
        schema_hash=s_hash,
        rows_count=int(df.shape[0]),
        columns_count=int(df.shape[1]),
        status="VALID",
        applied_transformation=applied_transformation,
        removed_rows_info=removed_rows_info
    )
    
    tree.versions.append(new_version)
    tree.current_version_id = new_version_id
    save_lineage_tree(tree)
    return new_version

def get_complete_dataset_versions(dataset_id: str) -> List[DatasetVersion]:
    """Returns only complete, valid dataset versions for a dataset."""
    tree = get_lineage_tree(dataset_id)
    return [v for v in tree.versions if v.is_complete_dataset and v.status == "VALID"]

def resolve_complete_dataset_version(dataset_id: str, version_id: Optional[str] = None) -> DatasetVersion:
    """
    Strictly resolves dataset versions classified as complete dataset versions (RAW_DATASET, COMPLETE_CLEANED_DATASET).
    Rejects ML artifact versions, split versions, and preparation outputs.
    """
    tree = get_lineage_tree(dataset_id)
    reconcile_and_migrate_lineage(tree)

    canonical_rows = None
    for v in tree.versions:
        if v.version_kind == DatasetVersionKind.RAW_DATASET.value:
            canonical_rows = v.rows_count
            break
    if canonical_rows is None and tree.versions:
        canonical_rows = tree.versions[0].rows_count

    allowed_kinds = {
        DatasetVersionKind.RAW_DATASET.value,
        DatasetVersionKind.COMPLETE_CLEANED_DATASET.value
    }
    
    valid_complete_versions = []
    for v in tree.versions:
        if not v.is_complete_dataset or v.is_ml_artifact or v.status != "VALID":
            continue
        if v.version_kind not in allowed_kinds:
            continue
        
        op = (v.applied_transformation or {}).get("operation", "")
        if op in ["ml_preparation", "dataset_preparation"] or v.preparation_id is not None:
            continue
            
        if canonical_rows is not None and v.rows_count != canonical_rows:
            user_approved = (v.applied_transformation or {}).get("user_approved_row_removal", False)
            if not user_approved:
                continue
                
        valid_complete_versions.append(v)

    if not valid_complete_versions:
        raise ValueError(f"No complete dataset versions available for dataset '{dataset_id}'.")

    if version_id:
        target_ver = next((v for v in valid_complete_versions if v.version_id == version_id), None)
        if not target_ver:
            raise ValueError(
                f"Version '{version_id}' is invalid, an ML preparation output, or a split artifact and cannot be resolved as a complete dataset version for EDA."
            )
        return target_ver

    # Default to latest complete dataset version (e.g. v2)
    return valid_complete_versions[-1]

def load_version_dataframe(dataset_id: str, version_id: Optional[str] = None) -> Tuple[pd.DataFrame, DatasetVersion]:
    ver = resolve_complete_dataset_version(dataset_id, version_id)

    fpath = Path(ver.file_path)
    if not fpath.exists():
        raise FileNotFoundError(f"Version file missing: {fpath}")
        
    if fpath.suffix == ".parquet":
        df = pd.read_parquet(fpath)
    else:
        # CSV fallback for raw v1
        from backend.ingestion.reader import load_dataset
        with open(fpath, "rb") as f:
            content = f.read()
        df, _ = load_dataset(content, fpath.name, dataset_id=dataset_id)
        
    return df, ver


