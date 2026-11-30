import pytest
import pandas as pd
from backend.eda.categorical import compute_categorical_summary

def test_categorical_summary():
    s = pd.Series(["apple", "Apple", "APPLE", "banana", "banana", None], name="fruit")
    summary = compute_categorical_summary(s)
    assert summary["column"] == "fruit"
    assert summary["distinct_count"] == 4
    assert summary["missing_count"] == 1
    assert len(summary["casing_inconsistencies"]) > 0
    assert summary["mode"] == "banana"
