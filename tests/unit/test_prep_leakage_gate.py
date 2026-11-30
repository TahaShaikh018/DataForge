import pytest
import pandas as pd
from backend.prep.leakage_gate import check_leakage_gate

def test_leakage_gate_pass():
    df = pd.DataFrame({
        "feature_1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "feature_2": [10.0, 20.0, 15.0, 25.0, 30.0],
        "target": [0, 1, 0, 1, 0]
    })
    res = check_leakage_gate(df, "target")
    assert res["leakage_status"] == "PASS"
    assert res["blocked"] is False

def test_leakage_gate_blocked_on_leak():
    # Duplicate target exactly as feature
    df = pd.DataFrame({
        "leaky_feature": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        "feature_2": [10.0, 20.0, 15.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    res = check_leakage_gate(df, "target")
    assert res["leakage_status"] == "BLOCKED"
    assert res["blocked"] is True
    assert "leaky_feature" in res["affected_columns"]
