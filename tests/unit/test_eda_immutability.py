import pytest
import hashlib
import pandas as pd
import numpy as np
from backend.eda.report import run_full_eda

def get_df_checksum(df: pd.DataFrame) -> str:
    """Computes a SHA-256 hash of the DataFrame's raw bytes to verify immutability."""
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    return hashlib.sha256(csv_bytes).hexdigest()

def test_source_dataset_immutability():
    np.random.seed(42)
    df = pd.DataFrame({
        "age": np.random.randint(18, 70, size=100),
        "income": np.random.normal(50000, 15000, size=100),
        "category": np.random.choice(["A", "B", "C"], size=100),
        "target": np.random.choice([0, 1], size=100)
    })
    
    hash_before = get_df_checksum(df)
    
    # Run full EDA
    report = run_full_eda(df, dataset_id="test_immutability_ds", target_column="target")
    
    hash_after = get_df_checksum(df)
    
    # Verify exact checksum identity
    assert hash_before == hash_after, "CRITICAL MUTATION ERROR: Source DataFrame was modified during EDA execution!"
    assert report is not None
    assert report["metadata"]["dataset_id"] == "test_immutability_ds"
