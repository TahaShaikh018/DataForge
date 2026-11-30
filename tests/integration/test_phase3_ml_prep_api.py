import pytest
import pandas as pd
from pathlib import Path

def test_full_phase3_ml_prep_api_workflow(client, sample_csv_with_missing_and_duplicates):
    # 1. Upload dataset
    upload_res = client.post(
        "/api/upload",
        files={"file": ("ml_sample.csv", sample_csv_with_missing_and_duplicates, "text/csv")}
    )
    assert upload_res.status_code == 200
    ds_id = upload_res.json()["dataset_metadata"]["dataset_id"]

    # 2. Standalone Leakage Check Endpoint
    leak_res = client.post(
        f"/api/datasets/{ds_id}/ml/leakage-check?target_column=age"
    )
    assert leak_res.status_code == 200
    leak_data = leak_res.json()
    assert "has_leakage" in leak_data

    # 3. Full ML Prep Endpoint Execution
    ml_prep_payload = {
        "target_column": "age",
        "problem_type": "regression",
        "split_strategy": "random",
        "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
        "random_seed": 42,
        "excluded_columns": ["user_id"],
        "transformations": {
            "imputation": {"score": "mean"},
            "encoding": {"category": "one_hot"},
            "scaling": {"score": "standard"}
        }
    }

    prep_res = client.post(
        f"/api/datasets/{ds_id}/ml/prep",
        json=ml_prep_payload
    )
    assert prep_res.status_code == 200
    prep_data = prep_res.json()
    
    assert prep_data["status"] == "SUCCESS"
    assert prep_data["target_analysis"]["target_column"] == "age"
    assert prep_data["source_version_id"] == "v1"
    assert prep_data["preparation_id"].startswith("prep_")
    assert prep_data["new_version_id"] is None

    # Verify generated artifact files exist on disk
    artifacts = prep_data["artifacts"]
    assert Path(artifacts["prepared_train_path"]).exists()
    assert Path(artifacts["prepared_test_path"]).exists()
    assert Path(artifacts["pipeline_manifest_path"]).exists()
    assert Path(artifacts["python_pipeline_script_path"]).exists()

    # 4. Fetch ML Pipeline Manifest Endpoint
    pipe_res = client.get(f"/api/datasets/{ds_id}/ml/pipeline")
    assert pipe_res.status_code == 200
    manifest = pipe_res.json()
    assert manifest["dataset_id"] == ds_id
    target_name = manifest["target"].get("target_column") or manifest["target"].get("column")
    assert target_name == "age"
