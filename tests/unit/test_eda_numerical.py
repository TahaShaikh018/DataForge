import pytest
import pandas as pd
import numpy as np
from backend.eda.numerical import compute_numerical_summary, compute_all_numerical_summaries
from backend.eda.distributions import classify_distribution_shape

def test_numerical_summary():
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, None], name="val")
    summary = compute_numerical_summary(s)
    assert summary["column"] == "val"
    assert summary["count"] == 5
    assert summary["missing_count"] == 1
    assert summary["mean"] == 30.0
    assert summary["median"] == 30.0
    assert summary["iqr"] == 20.0
    assert summary["distribution_shape"] in ["SYMMETRIC", "POSITIVELY_SKEWED", "NEGATIVELY_SKEWED"]

def test_distribution_precedence():
    # Near constant
    s1 = pd.Series([5.0] * 100 + [5.0000001])
    assert classify_distribution_shape(s1)["shape"] == "NEAR_CONSTANT"

    # Zero inflated
    s2 = pd.Series([0.0] * 80 + [1.0, 2.0, 3.0, 4.0])
    assert classify_distribution_shape(s2)["shape"] == "ZERO_INFLATED"

