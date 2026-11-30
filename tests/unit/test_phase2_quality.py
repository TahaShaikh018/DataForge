import pandas as pd
from backend.profiling.schema_detector import classify_dataset_schema
from backend.quality.missing import analyze_missingness
from backend.quality.duplicates import analyze_duplicates
from backend.quality.outliers import analyze_outliers
from backend.quality.validity import analyze_validity

def test_value_level_exact_duplicate_removal():
    df = pd.DataFrame({
        "col_a": ["A", "A", "B", "B", "C"],
        "col_b": [1, 1, 2, 2, 3]
    })
    schema_info = classify_dataset_schema(df)
    dup_res = analyze_duplicates(df, schema_info)
    assert dup_res["exact_duplicate_rows_count"] == 2
    
    # Exact value assertion after drop_duplicates
    df_dedup = df.drop_duplicates(keep="first")
    assert list(df_dedup["col_a"]) == ["A", "B", "C"]
    assert list(df_dedup["col_b"]) == [1, 2, 3]

def test_value_level_median_imputation():
    # 1.0, 3.0, 5.0, 100.0 -> Median = 4.0
    series = pd.Series([1.0, None, 3.0, 5.0, 100.0])
    median_val = float(series.dropna().median())
    assert median_val == 4.0
    
    imputed_series = series.fillna(median_val)
    assert list(imputed_series) == [1.0, 4.0, 3.0, 5.0, 100.0]

def test_value_level_whitespace_trimming():
    series = pd.Series(["  apple ", "banana\t", "cherry"])
    trimmed = series.str.strip()
    assert list(trimmed) == ["apple", "banana", "cherry"]

def test_duplicate_key_flagging_does_not_delete():
    df = pd.DataFrame({
        "customer_id": ["usr_1", "usr_1", "usr_2"],
        "order_amount": [100.0, 200.0, 300.0]
    })
    schema_info = classify_dataset_schema(df)
    dup_res = analyze_duplicates(df, schema_info)
    
    assert dup_res["has_duplicate_keys"] is True
    assert dup_res["duplicate_key_analysis"][0]["column"] == "customer_id"
    assert dup_res["duplicate_key_analysis"][0]["duplicate_key_count"] == 1
    assert dup_res["duplicate_key_analysis"][0]["affected_rows"] == 2
    # Verify no rows were deleted in analysis
    assert len(df) == 3

def test_outlier_small_sample_flagging():
    # N = 10 (< 15) -> marked statistically unreliable
    df = pd.DataFrame({
        "value": [10, 12, 11, 13, 12, 11, 10, 12, 11, 1000]
    })
    schema_info = classify_dataset_schema(df)
    outliers = analyze_outliers(df, schema_info)
    
    assert len(outliers) == 1
    assert outliers[0]["is_statistically_unreliable"] is True
