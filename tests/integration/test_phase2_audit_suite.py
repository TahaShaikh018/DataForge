import os
import hashlib
from pathlib import Path
import pytest
import pandas as pd
from backend.config import STORAGE_DIR, METADATA_DIR

def test_approval_binding_security(client, sample_csv_with_missing_and_duplicates):
    # 1. Upload dataset
    upload_res = client.post(
        "/api/upload",
        files={"file": ("binding_test.csv", sample_csv_with_missing_and_duplicates, "text/csv")}
    )
    assert upload_res.status_code == 200
    ds_id = upload_res.json()["dataset_metadata"]["dataset_id"]

    # 2. Get plan
    plan_res = client.post(f"/api/datasets/{ds_id}/plan")
    assert plan_res.status_code == 200
    plan = plan_res.json()
    action_ids = [a["action_id"] for a in plan["actions"]]

    # Case A: Exact approved plan -> PASS
    clean_ok = client.post(
        f"/api/datasets/{ds_id}/clean",
        json={"approved_plan": plan, "approved_action_ids": action_ids}
    )
    assert clean_ok.status_code == 200
    assert clean_ok.json()["status"] == "SUCCESS"

    # Case B: Tampered plan_id -> REJECT (400)
    tampered_id_plan = dict(plan)
    tampered_id_plan["plan_id"] = "plan_fake_id_123"
    res_b = client.post(
        f"/api/datasets/{ds_id}/clean",
        json={"approved_plan": tampered_id_plan, "approved_action_ids": action_ids}
    )
    assert res_b.status_code == 400
    assert "does not match stored plan" in res_b.json()["detail"]

    # Case C: Tampered action parameters -> REJECT (400)
    tampered_param_plan = json_deep_copy(plan)
    tampered_param_plan["actions"][0]["parameters"]["impute_value"] = 9999.0
    res_c = client.post(
        f"/api/datasets/{ds_id}/clean",
        json={"approved_plan": tampered_param_plan, "approved_action_ids": action_ids}
    )
    assert res_c.status_code == 400
    assert "altered" in res_c.json()["detail"].lower()

def json_deep_copy(obj):
    import json
    return json.loads(json.dumps(obj))

def test_idempotency_and_determinism(client, sample_csv_with_missing_and_duplicates):
    upload_res = client.post(
        "/api/upload",
        files={"file": ("det_test.csv", sample_csv_with_missing_and_duplicates, "text/csv")}
    )
    ds_id = upload_res.json()["dataset_metadata"]["dataset_id"]
    plan = client.post(f"/api/datasets/{ds_id}/plan").json()
    action_ids = [a["action_id"] for a in plan["actions"]]

    # Execute plan once
    res1 = client.post(f"/api/datasets/{ds_id}/clean", json={"approved_plan": plan, "approved_action_ids": action_ids}).json()
    v2_id = res1["new_version_id"]
    
    # Check v2 hash
    tree1 = client.get(f"/api/datasets/{ds_id}/lineage").json()
    v2_hash_1 = tree1["versions"][1]["file_hash"]

    # Re-run plan against v1 -> creates v3 cleanly with identical deterministic hash
    res2 = client.post(f"/api/datasets/{ds_id}/clean", json={"approved_plan": plan, "approved_action_ids": action_ids}).json()
    v3_id = res2["new_version_id"]
    tree2 = client.get(f"/api/datasets/{ds_id}/lineage").json()
    v3_hash_2 = tree2["versions"][2]["file_hash"]

    assert v2_id == "v2"
    assert v3_id == "v3"
    assert v2_hash_1 == v3_hash_2

def test_realistic_messy_dataset_e2e(client):
    messy_csv = """customer_id,age,signup_date,is_active,score,status
usr_101,25,2023-01-15,True,88.5,  Gold  
usr_101,25,2023-01-15,True,88.5,  Gold  
usr_102,,2023-02-20,False,90.0,Silver
usr_103,22,2023-03-10,True,,Bronze
usr_104,45,2023-04-05,True,95.5,Gold
usr_105,35,2023-05-12,False,60.0,Silver
""".encode("utf-8")

    # 1. Upload
    up_res = client.post("/api/upload", files={"file": ("messy_users.csv", messy_csv, "text/csv")})
    assert up_res.status_code == 200
    ds_id = up_res.json()["dataset_metadata"]["dataset_id"]
    raw_path = Path(up_res.json()["dataset_metadata"]["raw_file_path"])
    raw_hash_before = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    # 2. Get Plan
    plan_res = client.post(f"/api/datasets/{ds_id}/plan")
    assert plan_res.status_code == 200
    plan = plan_res.json()
    
    # Verify detected issues in plan
    actions = plan["actions"]
    ops = [a["operation"] for a in actions]
    assert "remove_exact_duplicates" in ops
    assert "flag_duplicate_keys" in ops
    assert "trim_whitespace" in ops

    # 3. Clean
    clean_res = client.post(f"/api/datasets/{ds_id}/clean", json={"approved_plan": plan})
    assert clean_res.status_code == 200
    clean_data = clean_res.json()
    assert clean_data["new_version_id"] == "v2"
    assert clean_data["actions_executed_count"] > 0

    # 4. Verify Raw Dataset Byte Immutability
    raw_hash_after = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert raw_hash_before == raw_hash_after

    # 5. Fetch preview of v2 and verify data values
    preview_res = client.get(f"/api/datasets/{ds_id}/preview?limit=10")
    assert preview_res.status_code == 200
    
    # 6. Verify Audit Logs
    audit_res = client.get(f"/api/datasets/{ds_id}/audit-log")
    assert audit_res.status_code == 200
    logs = audit_res.json()["audit_logs"]
    assert len(logs) > 0
    for log in logs:
        assert log["validation_result"] == "PASS"
        assert log["status"] == "SUCCESS"

def test_security_path_traversal(client):
    res = client.get("/api/datasets/../../etc/passwd/lineage")
    assert res.status_code in [404, 422, 400]
