import pytest
import pandas as pd
import numpy as np
from backend.eda.correlations import compute_correlations

def test_correlations_with_fdr():
    np.random.seed(42)
    x = np.linspace(0, 10, 100)
    y = 2 * x + np.random.normal(0, 0.5, 100) # strong correlation
    z = np.random.normal(0, 1, 100)           # noise
    
    df = pd.DataFrame({"x": x, "y": y, "z": z})
    res = compute_correlations(df)
    
    assert "strong_correlations" in res
    assert len(res["strong_correlations"]) > 0
    top_corr = res["strong_correlations"][0]
    assert top_corr["correlation"] > 0.9
    assert "adjusted_p_value" in top_corr
    assert top_corr["is_statistically_significant"] is True
