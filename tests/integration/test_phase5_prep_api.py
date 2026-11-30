import pytest
from pathlib import Path

def test_full_phase5_prep_api_workflow(client, sample_csv_with_missing_and_duplicates):
    # 1. Health check returns Phase 5+
    h_res = client.get("/health")
    assert h_res.status_code == 200
    assert h_res.json()["phase"] >= 5

    # 2. Upload dataset
    up_res = client.post(
        "/api/upload",
        files={"file": ("prep_sample.csv", sample_csv_with_missing_and_duplicates, "text/csv")}
    )
    assert up_res.status_code == 200
    ds_id = up_res.json()["dataset_metadata"]["dataset_id"]

    # 3. Generate Preparation Plan (ML_TRAINING mode)
    plan_payload = {
        "source_dataset_id": ds_id,
        "preparation_mode": "ML_TRAINING",
        "target_column": "age",
        "split_strategy": "random",
        "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
        "output_format": "csv"
    }

    plan_res = client.post(f"/api/datasets/{ds_id}/prepare/plan", json=plan_payload)
    assert plan_res.status_code == 200
    plan_data = plan_res.json()
    plan_id = plan_data["plan_id"]
    assert plan_id.startswith("plan_")

    # 4. Execute Preparation Plan
    exec_res = client.post(f"/api/datasets/{ds_id}/prepare/execute", json={"plan_id": plan_id})
    assert exec_res.status_code == 200
    exec_data = exec_res.json()

    assert exec_data["dataset_id"] == ds_id
    prep_id = exec_data["preparation_id"]
    assert exec_data["validation_status"] in ["READY", "READY_WITH_WARNINGS"]

    # Verify exported artifacts
    pkg = exec_data["artifact_package"]
    assert "prepared_train" in pkg["artifact_paths"]
    assert "prepared_test" in pkg["artifact_paths"]
    assert "manifest" in pkg["artifact_paths"]
    assert "checksums" in pkg["artifact_paths"]

    for k, p_str in pkg["artifact_paths"].items():
        assert Path(p_str).exists()

    # 5. Retrieve Preparation Endpoints
    list_res = client.get(f"/api/datasets/{ds_id}/preparations")
    assert list_res.status_code == 200
    assert len(list_res.json()["preparations"]) >= 1

    man_res = client.get(f"/api/datasets/{ds_id}/preparations/{prep_id}/manifest")
    assert man_res.status_code == 200
    assert man_res.json()["preparation_id"] == prep_id

    val_res = client.get(f"/api/datasets/{ds_id}/preparations/{prep_id}/validation")
    assert val_res.status_code == 200
    assert "status" in val_res.json()

    art_res = client.get(f"/api/datasets/{ds_id}/preparations/{prep_id}/artifacts")
    assert art_res.status_code == 200
    assert "checksums" in art_res.json()
