import os
import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def test_phase6_e2e_analyst_workflow():
    sample_csv = (
        b"user_id,age,signup_date,is_active,score,category\n"
        b"usr_101,25,2023-01-15,True,88.5,Gold\n"
        b"usr_101,25,2023-01-15,True,88.5,Gold\n"  # Exact duplicate
        b"usr_102,30,2023-02-20,False,72.0,Silver\n"
        b"usr_103,22,2023-03-10,True,79.0,Bronze\n"
        b"usr_104,45,2023-04-05,False,95.5,Gold\n"
        b"usr_105,34,2023-05-12,True,61.0,Silver\n"
        b"usr_106,29,2023-06-18,False,84.0,Gold\n"
        b"usr_107,41,2023-07-22,True,91.5,Bronze\n"
        b"usr_108,38,2023-08-30,False,77.5,Silver\n"
        b"usr_109,50,2023-09-14,True,89.0,Gold\n"
    )

    # 1. Health check returns Phase 6
    h_res = client.get("/health")
    assert h_res.status_code == 200
    assert h_res.json()["phase"] == 6

    # 2. Upload dataset (Version v1 created)
    up_res = client.post(
        "/api/upload",
        files={"file": ("analyst_sample.csv", sample_csv, "text/csv")}
    )
    assert up_res.status_code == 200
    profile_data = up_res.json()
    ds_id = profile_data["dataset_metadata"]["dataset_id"]
    assert ds_id.startswith("ds_")

    # 3. List Datasets Catalog (Dashboard API)
    catalog_res = client.get("/api/datasets")
    assert catalog_res.status_code == 200
    catalog = catalog_res.json()
    assert any(d["dataset_id"] == ds_id for d in catalog)

    # 4. Preview Head Rows (Overview Page API)
    prev_res = client.get(f"/api/datasets/{ds_id}/preview?limit=10")
    assert prev_res.status_code == 200
    assert prev_res.json()["preview_rows_count"] > 0

    # 5. Generate Phase 2 Cleaning Plan
    plan_res = client.post(f"/api/datasets/{ds_id}/plan?version_id=v1")
    assert plan_res.status_code == 200
    plan_data = plan_res.json()
    assert "actions" in plan_data

    # 6. Execute Cleaning (Transition v1 -> v2)
    clean_res = client.post(f"/api/datasets/{ds_id}/clean", json={"approved_plan": plan_data})
    assert clean_res.status_code == 200
    clean_out = clean_res.json()
    new_ver = clean_out["new_version_id"]
    assert new_ver == "v2"

    # 7. Check Version Lineage Tree
    lin_res = client.get(f"/api/datasets/{ds_id}/lineage")
    assert lin_res.status_code == 200
    lin_tree = lin_res.json()
    version_ids = [v["version_id"] for v in lin_tree["versions"]]
    assert new_ver in version_ids

    # 8. Run EDA Engine on Version v2
    eda_res = client.post(f"/api/datasets/{ds_id}/eda/analyze", json={"target_column": "score", "version_id": new_ver})
    if eda_res.status_code != 200:
        print("EDA RES ERROR:", eda_res.status_code, eda_res.json())
    assert eda_res.status_code == 200
    eda_report = eda_res.json()
    assert eda_report["metadata"]["dataset_version"] == new_ver

    # 9. Verify EDA Findings Severities (HIGH/MEDIUM/LOW/INFO - NO CRITICAL)
    findings_res = client.get(f"/api/datasets/{ds_id}/eda/findings")
    assert findings_res.status_code == 200
    for finding in findings_res.json()["findings"]:
        assert finding["severity"] in ["HIGH", "MEDIUM", "LOW", "INFO"]

    # 10. Scan Target Leakage
    leak_res = client.post(f"/api/datasets/{ds_id}/ml/leakage-check?target_column=score&version_id={new_ver}")
    assert leak_res.status_code == 200
    assert "has_leakage" in leak_res.json()

    # 11. Execute Phase 5 Preparation Plan
    prep_cfg = {
        "source_dataset_id": ds_id,
        "source_version_id": new_ver,
        "preparation_mode": "ML_TRAINING",
        "target_column": "score",
        "split_strategy": "RANDOM",
        "output_format": "csv"
    }
    prep_plan_res = client.post(f"/api/datasets/{ds_id}/prepare/plan", json=prep_cfg)
    assert prep_plan_res.status_code == 200
    p_plan = prep_plan_res.json()
    p_id = p_plan["plan_id"]

    prep_exec_res = client.post(f"/api/datasets/{ds_id}/prepare/execute", json={"plan_id": p_id})
    assert prep_exec_res.status_code == 200
    prep_out = prep_exec_res.json()
    prep_id = prep_out["preparation_id"]

    # 12. Test Safe Artifact File Download Endpoint
    download_res = client.get(f"/api/datasets/{ds_id}/preparations/{prep_id}/download/dataset_manifest.json")
    assert download_res.status_code == 200
    assert "dataset_id" in download_res.json()

    # 13. Test Path Traversal Protection
    bad_download = client.get(f"/api/datasets/{ds_id}/preparations/{prep_id}/download/../../main.py")
    assert bad_download.status_code in [400, 404]

    print("SUCCESS: Phase 6 E2E Analyst Workflow verified!")

if __name__ == "__main__":
    test_phase6_e2e_analyst_workflow()
