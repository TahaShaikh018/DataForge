import pytest
import pandas as pd
import numpy as np
from backend.eda.visualization import (
    sample_for_visualization,
    build_histogram_payload,
    build_boxplot_payload,
    build_bar_chart_payload,
    generate_all_visualizations
)

def test_isolated_subsampling():
    df = pd.DataFrame({"a": np.random.rand(10000)})
    sampled = sample_for_visualization(df, max_samples=1000)
    assert len(sampled) == 1000
    assert len(df) == 10000 # Source DataFrame is strictly immutable!

def test_chart_payloads():
    s_num = pd.Series(np.random.normal(50, 10, 200), name="score")
    hist = build_histogram_payload(s_num, "score", num_bins=10)
    assert hist["chart_type"] == "histogram"
    assert len(hist["bins"]) == 10
    
    box = build_boxplot_payload(s_num, "score")
    assert box["chart_type"] == "boxplot"
    assert "q1" in box and "median" in box and "q3" in box

    s_cat = pd.Series(["cat", "dog", "cat", "bird", "dog", "cat"], name="animal")
    bar = build_bar_chart_payload(s_cat, "animal")
    assert bar["chart_type"] == "bar_chart"
    assert bar["categories"][0]["category"] == "cat"
