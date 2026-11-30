import io
import pytest

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["phase"] >= 1

def test_upload_valid_csv(client, sample_csv_normal):
    response = client.post(
        "/api/upload",
        files={"file": ("test_users.csv", sample_csv_normal, "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()
    assert "dataset_metadata" in data
    assert data["dataset_metadata"]["original_filename"] == "test_users.csv"
    assert data["dataset_summary"]["total_rows"] == 5
    assert data["dataset_summary"]["total_columns"] == 6

    # Verify retrieval
    ds_id = data["dataset_metadata"]["dataset_id"]
    get_res = client.get(f"/api/datasets/{ds_id}")
    assert get_res.status_code == 200
    assert get_res.json()["dataset_metadata"]["dataset_id"] == ds_id

    # Verify preview
    prev_res = client.get(f"/api/datasets/{ds_id}/preview?limit=2")
    assert prev_res.status_code == 200
    prev_data = prev_res.json()
    assert prev_data["preview_rows_count"] == 2
    assert len(prev_data["data"]) == 2

def test_upload_invalid_extension(client):
    response = client.post(
        "/api/upload",
        files={"file": ("doc.txt", b"some text", "text/plain")}
    )
    assert response.status_code == 422
    assert "Unsupported file format" in response.json()["detail"]

def test_upload_empty_file(client):
    response = client.post(
        "/api/upload",
        files={"file": ("empty.csv", b"", "text/csv")}
    )
    assert response.status_code == 422
    assert "empty" in response.json()["detail"].lower()

def test_upload_json(client, sample_json_data):
    response = client.post(
        "/api/upload",
        files={"file": ("data.json", sample_json_data, "application/json")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["dataset_summary"]["total_rows"] == 3
    assert data["dataset_summary"]["total_columns"] == 4

def test_upload_xlsx(client, sample_xlsx_bytes):
    response = client.post(
        "/api/upload",
        files={"file": ("items.xlsx", sample_xlsx_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["dataset_summary"]["total_rows"] == 3
    assert data["dataset_summary"]["total_columns"] == 3
