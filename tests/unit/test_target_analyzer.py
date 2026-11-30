import pytest
import pandas as pd
from backend.ml.target_analyzer import analyze_target, separate_features_and_target
from backend.ml.config import TargetTypeEnum

def test_analyze_target_binary():
    df = pd.DataFrame({"age": [20, 30, 40, 50], "label": ["yes", "no", "yes", "no"]})
    res = analyze_target(df, "label")
    assert res.target_type == TargetTypeEnum.BINARY_CLASSIFICATION
    assert res.confidence == 1.0
    assert res.evidence["unique_count"] == 2

def test_analyze_target_multiclass():
    df = pd.DataFrame({"label": ["cat", "dog", "bird", "cat", "dog"]})
    res = analyze_target(df, "label")
    assert res.target_type == TargetTypeEnum.MULTICLASS_CLASSIFICATION
    assert res.evidence["unique_count"] == 3

def test_analyze_target_regression():
    df = pd.DataFrame({"price": [10.5, 20.1, 35.8, 42.0, 55.3, 62.1, 78.4, 89.9, 91.2, 105.4, 112.3, 120.5, 130.2, 140.5, 150.1, 160.2, 170.3, 180.4, 190.5, 200.6, 210.7, 220.8]})
    res = analyze_target(df, "price")
    assert res.target_type == TargetTypeEnum.REGRESSION

def test_separate_features_and_target():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "target": [0, 1]})
    X, y = separate_features_and_target(df, "target")
    assert "target" not in X.columns
    assert list(X.columns) == ["a", "b"]
    assert len(y) == 2
    assert list(y) == [0, 1]
