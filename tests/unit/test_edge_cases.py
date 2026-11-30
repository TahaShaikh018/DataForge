import pytest
import io
import pandas as pd
from backend.ingestion.reader import load_dataset, detect_csv_encoding_and_delimiter
from backend.profiling.schema_detector import classify_column, classify_dataset_schema
from backend.profiling.profiler import profile_dataset

def test_unicode_and_non_english():
    csv_data = """id,name,city,description
1,François,Paris,Développeur senior 🚀
2,田中太郎,Tokyo,ソフトウェアエンジニア
3,محمد,Cairo,مهندس برمجيات
""".encode("utf-8")
    
    df, meta = load_dataset(csv_data, "unicode.csv")
    assert df.shape == (3, 4)
    assert meta["encoding"].startswith("utf-8")
    
    profile = profile_dataset(df, meta)
    assert profile["dataset_summary"]["total_rows"] == 3
    assert profile["column_profiles"]["name"]["classification"]["primary_type"] == "categorical"

def test_unusual_delimiters_and_latin1_encoding():
    # Semicolon separated, Latin-1 encoded
    latin1_text = "id;nom;rôle\n1;René;Manager\n2;Hélène;Directeur\n"
    latin1_bytes = latin1_text.encode("latin1")
    
    enc, delim = detect_csv_encoding_and_delimiter(latin1_bytes)
    assert delim == ";"
    
    df, meta = load_dataset(latin1_bytes, "french_semicolon.csv")
    assert df.shape == (2, 3)
    assert meta["delimiter"] == ";"

def test_all_null_column():
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "empty_col": [None, None, None]
    })
    cls = classify_column(df["empty_col"], "empty_col")
    assert cls["primary_type"] == "constant"
    assert cls["confidence"] == 1.0
    assert "only null" in cls["reasoning"].lower()

def test_mixed_type_column():
    s = pd.Series([100, "two hundred", 300, "four hundred", 500])
    cls = classify_column(s, "mixed_col")
    assert cls["primary_type"] == "categorical"
    
    meta = {
        "dataset_id": "ds_test", "original_filename": "test.csv", "format": "csv",
        "file_size_bytes": 100, "encoding": "utf-8", "delimiter": ",", "sheet_names": [],
        "duplicate_columns": [], "has_duplicate_columns": False, "original_headers": ["mixed_col"],
        "rows_count": 5, "columns_count": 1
    }
    profile = profile_dataset(pd.DataFrame({"mixed_col": s}), meta)
    assert profile["column_profiles"]["mixed_col"]["classification"]["primary_type"] == "categorical"

def test_very_wide_dataset():
    # 300 columns, 5 rows
    data = {f"col_{i}": range(5) for i in range(300)}
    df = pd.DataFrame(data)
    meta = {
        "dataset_id": "ds_wide", "original_filename": "wide.csv", "format": "csv",
        "file_size_bytes": 5000, "encoding": "utf-8", "delimiter": ",", "sheet_names": [],
        "duplicate_columns": [], "has_duplicate_columns": False, "original_headers": list(df.columns),
        "rows_count": 5, "columns_count": 300
    }
    profile = profile_dataset(df, meta)
    assert profile["dataset_summary"]["total_columns"] == 300
    assert len(profile["column_profiles"]) == 300

def test_large_dataset_flag():
    # 105,000 rows x 2 cols (exceeds LARGE_DATASET_ROW_THRESHOLD = 100,000)
    df = pd.DataFrame({
        "id": range(105000),
        "val": [1.5] * 105000
    })
    meta = {
        "dataset_id": "ds_large", "original_filename": "large.csv", "format": "csv",
        "file_size_bytes": 2000000, "encoding": "utf-8", "delimiter": ",", "sheet_names": [],
        "duplicate_columns": [], "has_duplicate_columns": False, "original_headers": ["id", "val"],
        "rows_count": 105000, "columns_count": 2
    }
    profile = profile_dataset(df, meta)
    assert profile["is_large_dataset"] is True
    assert profile["dataset_summary"]["total_rows"] == 105000
