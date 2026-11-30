import hashlib
import time
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np


def generate_stable_row_id(
    row_series: pd.Series,
    row_index: int,
    dataset_id: str,
    version_id: str = "v1"
) -> str:
    """
    Generates a reproducible, stable row identity across preparation stages.
    Prefer:
    1. Reliable immutable primary key column if present.
    2. Otherwise deterministic SHA-256 hash of row index, dataset/version identity, and raw cell values.
    Calculated on raw input values prior to transformations, imputation, encoding, scaling, or drops.
    """
    # 1. Check for explicit immutable primary key column
    for id_col in ["id", "uuid", "row_id", "record_id"]:
        if id_col in row_series.index and pd.notna(row_series[id_col]):
            return f"pk_{dataset_id}_{row_series[id_col]}"

    # 2. Deterministic position + content hash
    sorted_cols = sorted(row_series.index)
    val_strs = [f"{col}:{'' if pd.isna(row_series[col]) else str(row_series[col])}" for col in sorted_cols]
    raw_content = f"{dataset_id}:{version_id}:{row_index}:" + "|".join(val_strs)
    hash_digest = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()[:16]
    return f"rid_{row_index}_{hash_digest}"


def generate_dataset_row_ids(
    df: pd.DataFrame,
    dataset_id: str,
    version_id: str = "v1"
) -> List[str]:
    """
    Generates an ordered list of stable row IDs for every row in a DataFrame.
    """
    if df.empty:
        return []
    
    row_ids = []
    for pos, (idx, row) in enumerate(df.iterrows()):
        r_idx = int(idx) if isinstance(idx, (int, np.integer)) else pos
        row_ids.append(generate_stable_row_id(row, r_idx, dataset_id, version_id))
    return row_ids


def compute_dataframe_row_fingerprints(
    df: pd.DataFrame,
    dataset_id: str = "ds",
    version_id: str = "v1"
) -> List[str]:
    """Backwards-compatible alias for generate_dataset_row_ids."""
    return generate_dataset_row_ids(df, dataset_id, version_id)


def build_split_provenance(
    df_raw: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame],
    test_df: pd.DataFrame,
    dataset_id: str,
    source_version_id: str,
    target_column: Optional[str],
    split_strategy: str,
    random_seed: int,
    ratios: Dict[str, float]
) -> Dict[str, Any]:
    """
    Builds a durable split provenance record persisting exact row IDs,
    partition membership arrays, counts, hashes, and row-ID generation method.
    """
    all_row_ids = generate_dataset_row_ids(df_raw, dataset_id, source_version_id)
    
    # Map row indices from df_raw to train_df, val_df, test_df
    # In split_data, DataFrame index is preserved from raw input
    train_indices = [i for i in range(len(df_raw)) if df_raw.index[i] in train_df.index]
    train_row_ids = [all_row_ids[i] for i in train_indices]

    val_row_ids = []
    if val_df is not None and not val_df.empty:
        val_indices = [i for i in range(len(df_raw)) if df_raw.index[i] in val_df.index]
        val_row_ids = [all_row_ids[i] for i in val_indices]

    test_indices = [i for i in range(len(df_raw)) if df_raw.index[i] in test_df.index]
    test_row_ids = [all_row_ids[i] for i in test_indices]

    # Source dataset content hash
    sorted_all_ids = sorted(all_row_ids)
    source_dataset_content_hash = hashlib.sha256("".join(sorted_all_ids).encode("utf-8")).hexdigest()

    # Partition membership hash
    membership_content = "".join(sorted(train_row_ids)) + ":" + "".join(sorted(val_row_ids)) + ":" + "".join(sorted(test_row_ids))
    partition_membership_hash = hashlib.sha256(membership_content.encode("utf-8")).hexdigest()

    # Split hash
    split_content = partition_membership_hash + f":{random_seed}:{split_strategy}"
    split_hash = hashlib.sha256(split_content.encode("utf-8")).hexdigest()

    train_set = set(train_row_ids)
    test_set = set(test_row_ids)
    overlap = train_set.intersection(test_set)
    is_valid_split = (len(test_df) > 0) and (len(overlap) == 0) and (len(train_df) < len(df_raw))

    return {
        "dataset_id": dataset_id,
        "source_dataset_id": dataset_id,
        "source_version_id": source_version_id,
        "target_column": target_column,
        "split_strategy": split_strategy,
        "random_state": random_seed,
        "split_seed": random_seed,
        "split_ratios": ratios,
        "train_ratio": ratios.get("train", 0.7),
        "validation_ratio": ratios.get("val", 0.15),
        "test_ratio": ratios.get("test", 0.15),
        "row_id_generation_method": "SHA256_POSITION_CONTENT_V1",
        "train_row_ids": train_row_ids,
        "validation_row_ids": val_row_ids,
        "test_row_ids": test_row_ids,
        "train_row_count": len(train_row_ids),
        "validation_row_count": len(val_row_ids),
        "test_row_count": len(test_row_ids),
        "source_dataset_content_hash": source_dataset_content_hash,
        "partition_membership_hash": partition_membership_hash,
        "split_hash": split_hash,
        "split_created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "is_valid_split": is_valid_split
    }


def verify_and_resolve_test_split(
    test_df: pd.DataFrame,
    split_provenance: Optional[Dict[str, Any]],
    dataset_id: str,
    source_version_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executes actual row-level set comparisons between incoming dataset row IDs
    and persisted training partition row IDs (train_row_ids, validation_row_ids, test_row_ids).
    Calculates exact overlap counts, percentages, and partition match rates.
    """
    ver_id = source_version_id or "v1"

    part_hash = split_provenance.get("partition_membership_hash") if split_provenance else None

    if not split_provenance:
        return {
            "verification_executed": False,
            "verification_status": "NOT_VERIFIABLE",
            "verification_reason": "No training partition row record found; cannot verify disjointness.",
            "is_valid": False,
            "reason": "No valid train/test split detected — missing split provenance.",
            "row_id_generation_method": "SHA256_POSITION_CONTENT_V1",
            "incoming_test_row_count": len(test_df),
            "expected_test_row_count": 0,
            "train_row_count": 0,
            "validation_row_count": 0,
            "stored_test_row_count": 0,
            "overlap_with_train_count": 0,
            "overlap_with_train_percentage": 0.0,
            "overlap_with_validation_count": 0,
            "overlap_with_validation_percentage": 0.0,
            "test_partition_match_count": 0,
            "test_partition_match_percentage": 0.0,
            "split_hash": None,
            "source_dataset_content_hash": None,
            "partition_membership_hash": None,
            "split_provenance_verified": False,
            "test_partition_verified": False
        }

    stored_train_ids = split_provenance.get("train_row_ids") or []
    stored_val_ids = split_provenance.get("validation_row_ids") or []
    stored_test_ids = split_provenance.get("test_row_ids") or []

    train_ids_set = set(stored_train_ids)
    val_ids_set = set(stored_val_ids)
    stored_test_ids_set = set(stored_test_ids)

    split_hash = split_provenance.get("split_hash")
    source_hash = split_provenance.get("source_dataset_content_hash") or split_provenance.get("source_dataset_hash")

    if not train_ids_set:
        return {
            "verification_executed": False,
            "verification_status": "NOT_VERIFIABLE",
            "verification_reason": "No training partition row record found; cannot verify disjointness.",
            "is_valid": False,
            "reason": "No valid train/test split detected — split provenance lacks training row IDs.",
            "row_id_generation_method": "SHA256_POSITION_CONTENT_V1",
            "incoming_test_row_count": len(test_df),
            "expected_test_row_count": len(stored_test_ids),
            "train_row_count": len(stored_train_ids),
            "validation_row_count": len(stored_val_ids),
            "stored_test_row_count": len(stored_test_ids),
            "overlap_with_train_count": 0,
            "overlap_with_train_percentage": 0.0,
            "overlap_with_validation_count": 0,
            "overlap_with_validation_percentage": 0.0,
            "test_partition_match_count": 0,
            "test_partition_match_percentage": 0.0,
            "split_hash": split_hash,
            "source_dataset_content_hash": source_hash,
            "partition_membership_hash": part_hash,
            "split_provenance_verified": False,
            "test_partition_verified": False
        }

    # Generate incoming row IDs
    incoming_row_ids = generate_dataset_row_ids(test_df, dataset_id, ver_id)
    incoming_set = set(incoming_row_ids)
    incoming_cnt = len(incoming_row_ids)

    # Perform set comparisons
    overlap_train_set = incoming_set.intersection(train_ids_set)
    overlap_val_set = incoming_set.intersection(val_ids_set)
    match_test_set = incoming_set.intersection(stored_test_ids_set)

    overlap_train_cnt = len(overlap_train_set)
    overlap_train_pct = float(round((overlap_train_cnt / incoming_cnt * 100.0), 2)) if incoming_cnt > 0 else 0.0

    overlap_val_cnt = len(overlap_val_set)
    overlap_val_pct = float(round((overlap_val_cnt / incoming_cnt * 100.0), 2)) if incoming_cnt > 0 else 0.0

    match_test_cnt = len(match_test_set)
    match_test_pct = float(round((match_test_cnt / len(stored_test_ids) * 100.0), 2)) if len(stored_test_ids) > 0 else 0.0

    source_total_rows = len(train_ids_set) + len(val_ids_set) + len(stored_test_ids_set)

    # Detect full-dataset reuse or training row overlap
    if overlap_train_cnt > 0 or overlap_val_cnt > 0 or incoming_cnt == source_total_rows:
        # Try extracting held-out test partition matching stored_test_ids
        matching_indices = [idx for idx, r_id in enumerate(incoming_row_ids) if r_id in stored_test_ids_set and r_id not in train_ids_set]

        if len(matching_indices) > 0 and len(matching_indices) == len(stored_test_ids):
            isolated_df = test_df.iloc[matching_indices].copy()
            return {
                "verification_executed": True,
                "verification_status": "PASSED",
                "verification_reason": "Held-out test partition successfully isolated from full dataset.",
                "is_valid": True,
                "isolated_test_df": isolated_df,
                "row_id_generation_method": "SHA256_POSITION_CONTENT_V1",
                "incoming_test_row_count": len(isolated_df),
                "expected_test_row_count": len(stored_test_ids),
                "train_row_count": len(stored_train_ids),
                "validation_row_count": len(stored_val_ids),
                "stored_test_row_count": len(stored_test_ids),
                "overlap_with_train_count": 0,
                "overlap_with_train_percentage": 0.0,
                "overlap_with_validation_count": 0,
                "overlap_with_validation_percentage": 0.0,
                "test_partition_match_count": len(isolated_df),
                "test_partition_match_percentage": 100.0,
                "split_hash": split_hash,
                "source_dataset_content_hash": source_hash,
                "partition_membership_hash": part_hash,
                "split_provenance_verified": True,
                "test_partition_verified": True
            }

        # Failure: full-dataset reuse or overlapping train rows
        if overlap_train_pct >= 99.9:
            reason = "Test set overlaps 100% with training rows — no valid holdout exists. Cannot certify this as a valid test evaluation."
        else:
            reason = "Incoming ML_TESTING data is not the persisted held-out test partition. The input contains rows from the original full source dataset and cannot be certified as a valid disjoint test evaluation."

        return {
            "verification_executed": True,
            "verification_status": "FAILED",
            "verification_reason": reason,
            "is_valid": False,
            "reason": reason,
            "row_id_generation_method": "SHA256_POSITION_CONTENT_V1",
            "incoming_test_row_count": incoming_cnt,
            "expected_test_row_count": len(stored_test_ids),
            "train_row_count": len(stored_train_ids),
            "validation_row_count": len(stored_val_ids),
            "stored_test_row_count": len(stored_test_ids),
            "overlap_with_train_count": overlap_train_cnt,
            "overlap_with_train_percentage": overlap_train_pct,
            "overlap_with_validation_count": overlap_val_cnt,
            "overlap_with_validation_percentage": overlap_val_pct,
            "test_partition_match_count": match_test_cnt,
            "test_partition_match_percentage": match_test_pct,
            "split_hash": split_hash,
            "source_dataset_content_hash": source_hash,
            "partition_membership_hash": part_hash,
            "split_provenance_verified": False,
            "test_partition_verified": False
        }

    # Zero overlap with train/val:
    # Check if it matches the stored held-out test partition exactly
    if match_test_cnt == incoming_cnt and match_test_cnt == len(stored_test_ids):
        return {
            "verification_executed": True,
            "verification_status": "PASSED",
            "verification_reason": "Incoming test data matches stored held-out test partition with zero training/validation overlap.",
            "is_valid": True,
            "isolated_test_df": test_df,
            "row_id_generation_method": "SHA256_POSITION_CONTENT_V1",
            "incoming_test_row_count": incoming_cnt,
            "expected_test_row_count": len(stored_test_ids),
            "train_row_count": len(stored_train_ids),
            "validation_row_count": len(stored_val_ids),
            "stored_test_row_count": len(stored_test_ids),
            "overlap_with_train_count": 0,
            "overlap_with_train_percentage": 0.0,
            "overlap_with_validation_count": 0,
            "overlap_with_validation_percentage": 0.0,
            "test_partition_match_count": match_test_cnt,
            "test_partition_match_percentage": 100.0,
            "split_hash": split_hash,
            "source_dataset_content_hash": source_hash,
            "partition_membership_hash": part_hash,
            "split_provenance_verified": True,
            "test_partition_verified": True
        }

    # Zero overlap with train/val, but external independent test dataset (does not match internal held-out partition)
    return {
        "verification_executed": True,
        "verification_status": "EXTERNAL_EVALUATION",
        "verification_reason": "External independent test dataset supplied with zero training/validation overlap.",
        "is_valid": True,
        "isolated_test_df": test_df,
        "row_id_generation_method": "SHA256_POSITION_CONTENT_V1",
        "incoming_test_row_count": incoming_cnt,
        "expected_test_row_count": len(stored_test_ids),
        "train_row_count": len(stored_train_ids),
        "validation_row_count": len(stored_val_ids),
        "stored_test_row_count": len(stored_test_ids),
        "overlap_with_train_count": 0,
        "overlap_with_train_percentage": 0.0,
        "overlap_with_validation_count": 0,
        "overlap_with_validation_percentage": 0.0,
        "test_partition_match_count": match_test_cnt,
        "test_partition_match_percentage": match_test_pct,
        "split_hash": split_hash,
        "source_dataset_content_hash": source_hash,
        "partition_membership_hash": part_hash,
        "split_provenance_verified": True,
        "test_partition_verified": False
    }
