import pytest
import hashlib
import pandas as pd
import numpy as np
from backend.prep.modes import execute_analytics_ready_mode
from backend.prep.config import PreparationConfig

def get_df_checksum(df: pd.DataFrame) -> str:
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    return hashlib.sha256(csv_bytes).hexdigest()

def test_source_dataset_immutability_in_preparation():
    np.random.seed(42)
    df = pd.DataFrame({
        "age": [20, 30, 40, 50],
        "income": [40000, 50000, 60000, 70000],
        "target": [0, 1, 0, 1]
    })
    
    hash_before = get_df_checksum(df)
    
    cfg = PreparationConfig(source_dataset_id="ds_immut", target_column="target")
    splits, meta = execute_analytics_ready_mode(df, cfg)
    
    hash_after = get_df_checksum(df)
    
    assert hash_before == hash_after, "Source DataFrame was mutated during preparation execution!"
    assert "prepared_dataset" in splits
