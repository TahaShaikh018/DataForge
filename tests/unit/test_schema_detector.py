import pandas as pd
from backend.profiling.schema_detector import classify_column, classify_dataset_schema

def test_classify_identifier():
    s = pd.Series([f"usr_{i}" for i in range(100)])
    cls = classify_column(s, "user_id")
    assert cls["primary_type"] == "identifier"
    assert cls["confidence"] >= 0.8

def test_classify_numerical():
    s = pd.Series([10.5, 23.1, 45.0, 12.8, 99.4, 34.2, 55.6, 78.9, 12.3, 44.1, 66.2, 90.0])
    cls = classify_column(s, "price")
    assert cls["primary_type"] == "numerical"

def test_classify_boolean():
    s = pd.Series(["True", "False", "True", "True", "False"])
    cls = classify_column(s, "is_active")
    assert cls["primary_type"] == "boolean"

def test_classify_datetime():
    s = pd.Series(["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"])
    cls = classify_column(s, "created_at")
    assert cls["primary_type"] == "datetime"

def test_classify_ordinal():
    s = pd.Series(["Low", "Medium", "High", "Low", "High"])
    cls = classify_column(s, "risk_level")
    assert cls["primary_type"] == "ordinal"
    assert cls["is_ambiguous"] is True

def test_classify_constant():
    s = pd.Series(["constant_val"] * 50)
    cls = classify_column(s, "status")
    assert cls["primary_type"] == "constant"

def test_classify_ambiguous_low_cardinality_numeric():
    s = pd.Series([1, 2, 1, 2, 1, 2, 1, 2])
    cls = classify_column(s, "group_code")
    assert cls["primary_type"] in ["categorical", "numerical"]
    assert cls["is_ambiguous"] is True
