import pytest

def test_full_cleaning_api_workflow(client, sample_csv_with_missing_and_duplicates):
    # 1. Upload dataset
    upload_res = client.post(
        "/api/upload",
        files={"file": ("dirty_data.csv", sample_csv_with_missing_and_duplicates, "text/csv")}
    )
    assert upload_res.status_code == 200
    upload_data = upload_res.json()
    ds_id = upload_data["dataset_metadata"]["dataset_id"]

    # 2. Generate cleaning plan
    plan_res = client.post(f"/api/datasets/{ds_id}/plan")
    assert plan_res.status_code == 200
    plan_data = plan_res.json()
    assert plan_data["dataset_id"] == ds_id
    assert len(plan_data["actions"]) > 0

    # 3. Test Plan Binding Failure (Modify hash)
    tampered_plan = dict(plan_data)
    tampered_plan["plan_hash"] = "invalid_tampered_hash"
    
    clean_fail_res = client.post(
        f"/api/datasets/{ds_id}/clean",
        json={"approved_plan": tampered_plan, "approved_action_ids": None}
    )
    assert clean_fail_res.status_code == 400
    assert "altered" in clean_fail_res.json()["detail"].lower()

    # 4. Execute valid approved cleaning plan
    clean_res = client.post(
        f"/api/datasets/{ds_id}/clean",
        json={"approved_plan": plan_data, "approved_action_ids": None}
    )
    assert clean_res.status_code == 200
    clean_out = clean_res.json()
    assert clean_out["status"] == "SUCCESS"
    assert clean_out["new_version_id"] == "v2"
    assert clean_out["actions_executed_count"] > 0

    # 5. Fetch Audit Logs
    audit_res = client.get(f"/api/datasets/{ds_id}/audit-log")
    assert audit_res.status_code == 200
    audit_data = audit_res.json()
    assert len(audit_data["audit_logs"]) > 0

    # 6. Fetch Dataset Lineage Tree
    lineage_res = client.get(f"/api/datasets/{ds_id}/lineage")
    assert lineage_res.status_code == 200
    lineage_data = lineage_res.json()
    assert lineage_data["current_version_id"] == "v2"
    assert len(lineage_data["versions"]) == 2
    assert lineage_data["versions"][0]["version_id"] == "v1"
    assert lineage_data["versions"][1]["version_id"] == "v2"

def test_cleaning_with_default_omitted_plan(client, sample_csv_with_missing_and_duplicates):
    upload_res = client.post(
        "/api/upload",
        files={"file": ("dirty_data2.csv", sample_csv_with_missing_and_duplicates, "text/csv")}
    )
    ds_id = upload_res.json()["dataset_metadata"]["dataset_id"]
    client.post(f"/api/datasets/{ds_id}/plan")

    # Execute clean with empty body / omitted approved_plan
    clean_res = client.post(f"/api/datasets/{ds_id}/clean", json={})
    assert clean_res.status_code == 200
    assert clean_res.json()["status"] == "SUCCESS"

def test_cleaning_with_swagger_placeholder_plan(client, sample_csv_with_missing_and_duplicates):
    upload_res = client.post(
        "/api/upload",
        files={"file": ("dirty_data3.csv", sample_csv_with_missing_and_duplicates, "text/csv")}
    )
    ds_id = upload_res.json()["dataset_metadata"]["dataset_id"]
    plan_res = client.post(f"/api/datasets/{ds_id}/plan").json()

    # Create dummy payload with plan_id: "string" like OpenAPI default
    placeholder_plan = dict(plan_res)
    placeholder_plan["plan_id"] = "string"

    clean_res = client.post(f"/api/datasets/{ds_id}/clean", json={"approved_plan": placeholder_plan})
    assert clean_res.status_code == 200
    assert clean_res.json()["status"] == "SUCCESS"


