import pandas as pd
from backend.ingestion.reader import load_dataset
from backend.profiling.profiler import profile_dataset

def test_profile_dataset(sample_csv_normal):
    df, meta = load_dataset(sample_csv_normal, "users.csv")
    profile = profile_dataset(df, meta)
    
    assert profile["dataset_summary"]["total_rows"] == 5
    assert profile["dataset_summary"]["total_columns"] == 6
    assert profile["dataset_summary"]["missing_cells"] == 0
    assert profile["dataset_summary"]["duplicate_rows_count"] == 0
    assert "age" in profile["column_profiles"]
    
    age_stats = profile["column_profiles"]["age"]["statistics"]
    assert age_stats["min"] == 22
    assert age_stats["max"] == 45
    assert age_stats["mean"] == 31.4

def test_profile_dataset_with_missing_and_duplicates(sample_csv_with_missing_and_duplicates):
    df, meta = load_dataset(sample_csv_with_missing_and_duplicates, "missing_dups.csv")
    profile = profile_dataset(df, meta)
    
    assert profile["dataset_summary"]["total_rows"] == 5
    assert profile["dataset_summary"]["duplicate_rows_count"] == 1
    assert profile["dataset_summary"]["has_duplicates"] is True
    assert profile["dataset_summary"]["missing_cells"] > 0
