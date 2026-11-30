import pytest
import pandas as pd
from backend.ml.exclusion import analyze_feature_exclusions

def test_feature_exclusion_rules():
    X = pd.DataFrame({
        "user_drop": [1, 2, 3, 4, 5],
        "all_null": [None, None, None, None, None],
        "constant": [42, 42, 42, 42, 42],
        "user_id": ["u1", "u2", "u3", "u4", "u5"],
        "valid_num": [10.5, 20.2, 15.3, 40.1, 50.9],
        "valid_cat": ["A", "B", "A", "B", "A"]
    })
    
    rep = analyze_feature_exclusions(X, user_excluded_columns=["user_drop"])
    assert "valid_num" in rep.retained_features
    assert "valid_cat" in rep.retained_features
    
    excluded_names = [e.column for e in rep.excluded_features]
    assert "user_drop" in excluded_names
    assert "all_null" in excluded_names
    assert "constant" in excluded_names
    assert "user_id" in excluded_names
