import pytest
import pandas as pd
from backend.ml.leakage import detect_leakage, check_cross_split_contamination

def test_detect_exact_target_leakage():
    y = pd.Series([10, 20, 30, 40, 50])
    X = pd.DataFrame({"age": [25, 30, 35, 40, 45], "target_copy": [10, 20, 30, 40, 50]})
    
    rep = detect_leakage(X, y)
    assert rep.has_leakage is True
    assert rep.confirmed_leakage_count >= 1
    leak_item = [i for i in rep.items if i.feature == "target_copy"][0]
    assert leak_item.leakage_type == "TARGET_LEAKAGE"
    assert leak_item.severity == "CONFIRMED_LEAKAGE"

def test_detect_correlation_proxy_leakage():
    y = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    X = pd.DataFrame({"proxy": [10.0, 25.0, 25.0, 45.0, 48.0]})
    
    rep = detect_leakage(X, y)
    assert rep.has_leakage is True
    assert rep.potential_leakage_count >= 1
    item = [i for i in rep.items if i.feature == "proxy"][0]
    assert item.leakage_type == "HIGH_CORRELATION_PROXY"
    assert item.severity == "POTENTIAL_LEAKAGE"

def test_detect_post_outcome_feature():
    y = pd.Series([0, 1, 0, 1])
    X = pd.DataFrame({"discharge_date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]})
    
    rep = detect_leakage(X, y)
    assert rep.has_leakage is True
    item = rep.items[0]
    assert item.leakage_type == "POST_OUTCOME_FEATURE"

def test_synthetic_direct_numeric_encoding_leakage():
    """Test 2: Direct numeric encoding of categorical target (e.g. out/not_out -> 1/0)."""
    y = pd.Series(["out", "not_out", "out", "not_out", "out", "out"])
    X = pd.DataFrame({
        "runs": [45, 12, 88, 3, 99, 100],
        "is_out_flag": [0, 1, 0, 1, 0, 0] # exact numeric encoding / inverse factorized code
    })

    rep = detect_leakage(X, y)
    assert rep.has_leakage is True
    assert rep.confirmed_leakage_count >= 1
    flag_item = [i for i in rep.items if i.feature == "is_out_flag"][0]
    assert flag_item.leakage_type == "TARGET_LEAKAGE"
    assert flag_item.severity == "CONFIRMED_LEAKAGE"

def test_synthetic_near_perfect_association_leakage():
    """Test 3: Near-perfect correlation (|r| >= 0.999)."""
    y = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    X = pd.DataFrame({
        "derived_target": [10.0001, 20.0002, 30.0001, 40.0003, 50.0002, 60.0001]
    })

    rep = detect_leakage(X, y)
    assert rep.has_leakage is True
    item = rep.items[0]
    assert item.leakage_type == "TARGET_LEAKAGE"
    assert item.severity == "CONFIRMED_LEAKAGE"

def test_synthetic_clean_dataset_remains_pass():
    """Test 5: Clean dataset with normal predictive correlation (|r| < 0.95) passes."""
    y = pd.Series([10, 20, 30, 40, 50, 60, 70, 80])
    X = pd.DataFrame({
        "feature_a": [15, 12, 35, 25, 60, 45, 80, 65], # normal predictive correlation (~0.92 < 0.95)
        "feature_b": [5, 15, 10, 30, 20, 40, 35, 50]    # moderate correlation
    })

    rep = detect_leakage(X, y)
    # Ensure normal correlated features are not falsely flagged as confirmed leakage
    confirmed = [i for i in rep.items if i.severity == "CONFIRMED_LEAKAGE"]
    assert len(confirmed) == 0

def test_cross_split_contamination():
    train_df = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})
    test_df = pd.DataFrame({"a": [3, 4, 5], "b": [30, 40, 50]})
    
    res = check_cross_split_contamination(train_df, test_df)
    assert res["contamination_detected"] is True
    assert res["exact_duplicate_rows"] == 1
