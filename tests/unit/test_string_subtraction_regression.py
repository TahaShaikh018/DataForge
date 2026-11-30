import io
import pandas as pd
import pytest
from backend.ingestion.reader import load_dataset
from backend.profiling.profiler import profile_dataset
from backend.profiling.schema_detector import classify_dataset_schema
from backend.quality.outliers import analyze_outliers
from backend.quality.validity import analyze_validity
from backend.rules.rule_engine import build_preparation_plan

def test_batting_dataset_profiling_no_string_subtraction():
    """
    Tests that a cricket batting dataset (mirroring df_batting.csv structure with string and numeric-looking string columns)
    is profiled successfully without triggering TypeError: unsupported operand type(s) for -: 'str' and 'str'.
    """
    csv_data = (
        "match_id,match,batsmanName,teamInnings,battingPos,runs,balls,4s,6s,SR\n"
        "match_001,IND vs PAK,V Kohli,IND,3,82,53,6,4,154.71\n"
        "match_001,IND vs PAK,B Azam,PAK,1,40,37,1,2,108.10\n"
        "match_002,IND vs SA,V Kohli,IND,3,12,11,1,0,109.09\n"
        "match_002,IND vs SA,Q de Kock,SA,1,51,32,3,4,159.37\n"
        "match_003,IND vs ZIM,R Sharma,IND,2,15,13,2,0,115.38\n"
        "match_003,IND vs ZIM,SA Yadav,IND,4,61,25,6,4,244.00\n"
    )
    
    file_bytes = csv_data.encode("utf-8")
    df, meta = load_dataset(file_bytes, "df_batting.csv", dataset_id="ds_batting_test")
    
    # Run schema classification and verify required role assignments
    schema_info = classify_dataset_schema(df)
    classifications = schema_info["column_classifications"]
    
    assert classifications["runs"]["primary_type"] == "numerical"
    assert classifications["balls"]["primary_type"] == "numerical"
    assert classifications["4s"]["primary_type"] == "numerical"
    assert classifications["6s"]["primary_type"] == "numerical"
    assert classifications["SR"]["primary_type"] == "numerical"
    assert classifications["battingPos"]["primary_type"] == "numerical"
    assert classifications["batsmanName"]["primary_type"] == "categorical"
    assert classifications["teamInnings"]["primary_type"] == "categorical"
    assert classifications["match"]["primary_type"] == "categorical"
    assert classifications["match_id"]["primary_type"] == "identifier"
    
    # Run complete profiling pipeline - MUST NOT raise TypeError: unsupported operand type(s) for -: 'str' and 'str'
    profile_results = profile_dataset(df, meta)
    assert profile_results["dataset_summary"]["total_rows"] == 6
    assert profile_results["dataset_summary"]["total_columns"] == 10
    
    # Verify quality, validity, outliers and plan generation on object-typed DataFrame
    outlier_res = analyze_outliers(df, schema_info)
    assert isinstance(outlier_res, list)
    
    validity_res = analyze_validity(df, schema_info)
    assert isinstance(validity_res, list)
    
    plan = build_preparation_plan(df, schema_info, "ds_batting_test", "v1")
    assert plan.plan_id.startswith("plan_")

def test_column_types_profiling_coverage():
    """
    Tests profiling across all column types:
    - Normal numerical columns
    - Numeric-looking string columns
    - Categorical columns
    - Identifier columns
    - Mixed-type columns
    - Empty/null-heavy columns
    """
    df = pd.DataFrame({
        "user_id": [f"usr_{i:03d}" for i in range(20)],                             # Identifier
        "normal_num": [10.5, 20.2, 15.1, 40.0, 35.5, 12.0, 8.4, 9.9, 11.1, 22.2] * 2, # Normal numerical
        "numeric_str": ["10", "20", "15", "40", "35", "12", "8", "9", "11", "22"] * 2, # Numeric-looking strings
        "category_col": ["A", "B", "C", "A", "B", "C", "A", "B", "C", "A"] * 2,        # Categorical
        "mixed_col": [10, "twenty", 30, None, "fifty", 60, 70, 80, 90, 100] * 2,      # Mixed-type
        "null_heavy": [None, None, None, None, None, None, None, None, 1.0, 2.0] * 2  # Null-heavy
    })
    
    meta = {
        "dataset_id": "ds_coverage_test",
        "original_filename": "coverage.csv",
        "format": "csv",
        "file_size_bytes": 1024,
        "rows_count": len(df),
        "columns_count": len(df.columns)
    }
    
    schema_info = classify_dataset_schema(df)
    profile_results = profile_dataset(df, meta)
    
    assert profile_results["dataset_summary"]["total_rows"] == 20
    assert profile_results["dataset_summary"]["total_columns"] == 6
    
    # Ensure stats are populated without errors
    assert profile_results["column_profiles"]["normal_num"]["statistics"]["min"] == 8.4
    assert profile_results["column_profiles"]["numeric_str"]["statistics"]["min"] == 8.0
    assert profile_results["column_profiles"]["category_col"]["statistics"]["unique_count"] == 3
    assert profile_results["column_profiles"]["user_id"]["statistics"]["count"] == 20
