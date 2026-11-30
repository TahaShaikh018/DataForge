import os
from pathlib import Path
import pytest
from backend.config import STORAGE_DIR

def test_api_upload_pipe_separated_utf8(client):
    content = "user_id|name|score|created_at\nu101|François 🇫🇷|98.5|2023-08-01\nu102|日本語 🇯🇵|88.0|2023-08-02\n".encode("utf-8")
    response = client.post(
        "/api/upload",
        files={"file": ("pipe_data.csv", content, "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["dataset_metadata"]["delimiter"] == "|"
    assert data["dataset_summary"]["total_rows"] == 2
    assert data["dataset_summary"]["total_columns"] == 4

def test_raw_file_protection(client):
    content = "a,b,c\n1,2,3\n4,5,6\n".encode("utf-8")
    response = client.post(
        "/api/upload",
        files={"file": ("protection_test.csv", content, "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()
    
    raw_path_str = data["dataset_metadata"]["raw_file_path"]
    raw_path = Path(raw_path_str)
    
    # 1. Confirm file exists on disk
    assert raw_path.exists()
    
    # 2. Confirm content on disk matches exact original uploaded bytes
    with open(raw_path, "rb") as f:
        disk_bytes = f.read()
    assert disk_bytes == content

def test_preview_non_existent_dataset(client):
    res = client.get("/api/datasets/non_existent_id/preview")
    assert res.status_code == 404
