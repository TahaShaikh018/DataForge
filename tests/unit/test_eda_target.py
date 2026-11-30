import pytest
import pandas as pd
import numpy as np
from backend.eda.target_analysis import analyze_target_column

def test_classification_target_analysis():
    df = pd.DataFrame({
        "feature_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "target": ["A", "A", "A", "A", "A", "A", "A", "A", "B", "B"]
    })
    res = analyze_target_column(df, "target")
    assert res["target_configured"] is True
    assert res["target_type"] == "classification"
    assert res["class_counts"]["A"] == 8
    assert res["class_counts"]["B"] == 2
    assert res["imbalance_ratio"] == 4.0
    assert res["minority_class"] == "B"
    assert res["majority_class"] == "A"
    assert res["missing_count"] == 0

def test_regression_target_analysis():
    np.random.seed(42)
    y = np.random.normal(loc=50.0, scale=10.0, size=100)
    df = pd.DataFrame({"feat": np.random.rand(100), "target": y})
    res = analyze_target_column(df, "target")
    assert res["target_configured"] is True
    assert res["target_type"] == "regression"
    assert "mean" in res
    assert "std" in res
    assert "skewness" in res
    assert "percentiles" in res
    assert res["percentiles"]["50%"] == pytest.approx(float(np.median(y)), rel=1e-2)
