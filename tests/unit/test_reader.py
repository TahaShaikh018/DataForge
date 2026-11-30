import pytest
from backend.ingestion.reader import load_dataset, detect_csv_encoding_and_delimiter
from backend.ingestion.file_validator import FileValidationError

def test_load_csv_normal(sample_csv_normal):
    df, meta = load_dataset(sample_csv_normal, "users.csv")
    assert df.shape == (5, 6)
    assert meta["format"] == "csv"
    assert meta["delimiter"] == ","
    assert meta["rows_count"] == 5
    assert meta["columns_count"] == 6
    assert meta["has_duplicate_columns"] is False

def test_load_csv_duplicate_columns(sample_csv_duplicate_columns):
    df, meta = load_dataset(sample_csv_duplicate_columns, "dup_cols.csv")
    assert meta["has_duplicate_columns"] is True
    assert "age" in meta["duplicate_columns"]
    assert len(df.columns) == 4

def test_load_json(sample_json_data):
    df, meta = load_dataset(sample_json_data, "products.json")
    assert df.shape == (3, 4)
    assert meta["format"] == "json"

def test_load_xlsx(sample_xlsx_bytes):
    df, meta = load_dataset(sample_xlsx_bytes, "items.xlsx")
    assert df.shape == (3, 3)
    assert meta["format"] == "xlsx"
    assert "Sheet1" in meta["sheet_names"]

def test_load_empty_dataset():
    empty_json = b"[]"
    with pytest.raises(FileValidationError) as exc:
        load_dataset(empty_json, "empty.json")
    assert exc.value.code == "EMPTY_DATASET"

def test_detect_delimiter():
    tsv_bytes = b"a\tb\tc\n1\t2\t3"
    enc, delim = detect_csv_encoding_and_delimiter(tsv_bytes)
    assert delim == "\t"
