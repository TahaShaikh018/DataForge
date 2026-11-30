import pytest
import os
import json
import pandas as pd
from fastapi.testclient import TestClient
from backend.main import app
from backend.prep.storage import get_preparation_dir
from backend.prep.packager import build_and_export_artifact_package
from backend.prep.models import ValidationReport, ReadinessStatus

client = TestClient(app)

def test_artifact_preview_and_security(tmp_path):
    dataset_id = "ds_preview_test"
    prep_id = "prep_preview_123"
    prep_dir = get_preparation_dir(dataset_id, prep_id)
    prep_dir.mkdir(parents=True, exist_ok=True)

    df_splits = {
        "train": pd.DataFrame({"age": [25, 30, 35, 40], "score": [88.5, 92.0, 75.5, 99.0]})
    }
    val_report = ValidationReport(
        preparation_id=prep_id,
        status=ReadinessStatus.READY,
        is_valid=True,
        checks_passed=["completeness"],
        checks_failed=[],
        warnings=[],
        failure_reasons=[]
    )

    package_res = build_and_export_artifact_package(
        dataset_id=dataset_id,
        preparation_id=prep_id,
        mode="ANALYTICS_READY",
        df_splits=df_splits,
        manifest_data={"dataset_id": dataset_id, "preparation_id": prep_id},
        validation_report=val_report
    )

    # 1. Test Get Preparation Artifacts
    res = client.get(f"/api/datasets/{dataset_id}/preparations/{prep_id}/artifacts")
    assert res.status_code == 200
    data = res.json()
    assert "artifacts" in data
    artifacts = data["artifacts"]
    assert len(artifacts) >= 3  # CSV, manifest, validation, checksums
    csv_art = next((a for a in artifacts if a["filename"] == "prepared_dataset.csv"), None)
    assert csv_art is not None
    assert csv_art["artifact_type"] == "csv"
    assert csv_art["preview_supported"] is True
    assert "preview_endpoint" in csv_art

    # 2. Test Preview CSV
    res_csv = client.get(f"/api/datasets/{dataset_id}/preparations/{prep_id}/preview/prepared_dataset.csv?offset=0&limit=2")
    assert res_csv.status_code == 200
    csv_data = res_csv.json()
    assert csv_data["artifact_type"] == "csv"
    assert csv_data["total_rows"] == 4
    assert csv_data["total_columns"] == 2
    assert csv_data["columns"] == ["age", "score"]
    assert len(csv_data["rows"]) == 2
    assert csv_data["is_partial"] is True

    # 3. Test Preview JSON (Manifest)
    res_json = client.get(f"/api/datasets/{dataset_id}/preparations/{prep_id}/preview/dataset_manifest.json")
    assert res_json.status_code == 200
    json_data = res_json.json()
    assert json_data["artifact_type"] == "json"
    assert json_data["parsed_json"]["preparation_id"] == prep_id
    assert "content" in json_data

    # 4. Security Check: Path Traversal Prevention
    res_bad = client.get(f"/api/datasets/{dataset_id}/preparations/{prep_id}/preview/../../main.py")
    assert res_bad.status_code in [400, 404]

    # 5. Non-existent file
    res_404 = client.get(f"/api/datasets/{dataset_id}/preparations/{prep_id}/preview/nonexistent_file.csv")
    assert res_404.status_code == 404
