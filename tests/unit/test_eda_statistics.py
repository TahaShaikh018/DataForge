import pytest
import pandas as pd
import numpy as np
from backend.eda.statistics import run_two_sample_test, run_chi_square, calculate_fdr_p_values, determine_effect_severity

def test_two_sample_test():
    s1 = pd.Series(np.random.normal(10, 2, 50))
    s2 = pd.Series(np.random.normal(15, 2, 50))
    res = run_two_sample_test(s1, s2)
    assert res is not None
    assert res["p_value"] < 0.001
    assert res["cohen_d"] > 1.0
    assert res["effect_severity"] in ["HIGH", "CRITICAL"]

def test_chi_square_test():
    cat1 = pd.Series(["A"] * 50 + ["B"] * 50)
    cat2 = pd.Series(["X"] * 45 + ["Y"] * 5 + ["X"] * 5 + ["Y"] * 45)
    res = run_chi_square(cat1, cat2)
    assert res is not None
    assert res["p_value"] < 0.001
    assert res["cramer_v"] > 0.5
    assert res["effect_severity"] in ["HIGH", "CRITICAL"]

def test_fdr_calculation():
    raw_p = [0.001, 0.01, 0.04, 0.20, 0.50]
    adj_p = calculate_fdr_p_values(raw_p)
    assert len(adj_p) == len(raw_p)
    assert all(a >= r for a, r in zip(adj_p, raw_p))
    # Adjusted p-values must be monotonically non-decreasing when sorted by raw p
    sorted_pairs = sorted(zip(raw_p, adj_p), key=lambda x: x[0])
    adj_sorted = [p[1] for p in sorted_pairs]
    assert adj_sorted == sorted(adj_sorted)
