import pytest
import pandas as pd
from backend.prep.manifest import build_dataset_manifest
from backend.prep.models import ReadinessStatus

def test_manifest_building():
    df_splits = {"train": pd.DataFrame({"age": [25, 30], "churn": [0, 1]})}
    man = build_dataset_manifest(
        dataset_id="ds_1",
        preparation_id="prep_1",
        source_version_id="v1",
        preparation_mode="ML_TRAINING",
        target_column="churn",
        feature_columns=["age"],
        excluded_columns=["user_id"],
        transformations={"scaling": "standard"},
        pipeline_id="pipe_1",
        pipeline_version="1.0",
        split_strategy="random",
        split_ratios={"train": 0.8, "test": 0.2},
        df_splits=df_splits,
        validation_status=ReadinessStatus.READY,
        warnings=[],
        leakage_status="PASS",
        artifacts={"train": "path/train.csv"},
        checksums={"train": "abc123sha"}
    )
    assert man.dataset_id == "ds_1"
    assert man.preparation_id == "prep_1"
    assert man.row_counts["train"] == 2
    assert man.column_counts["train"] == 2
    assert man.validation_status == ReadinessStatus.READY
