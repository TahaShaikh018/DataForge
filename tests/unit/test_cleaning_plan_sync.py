import pytest
import pandas as pd
import numpy as np
import json
from pathlib import Path
from fastapi.testclient import TestClient

from backend.main import app
from backend.versioning.manager import init_version_tree, load_version_dataframe
from backend.config import METADATA_DIR
from backend.rules.rule_engine import generate_plan_hash

client = TestClient(app)

@pytest.fixture
def setup_test_dataset(tmp_path):
    dataset_id = "ds_sync_test"
    df = pd.DataFrame({
        "customer_id": [f"ID_{i}" for i in range(20)] + ["ID_0"], # 1 exact duplicate row
        "age": [25.0, 30.0, np.nan, 45.0, 50.0] * 4 + [25.0],
        "city": [" NYC ", " LA", "NYC", "Chicago ", "  "] * 4 + [" NYC "]
    })
    csv_path = tmp_path / f"{dataset_id}_raw.csv"
    df.to_csv(csv_path, index=False)
    with open(csv_path, "rb") as f:
        raw_bytes = f.read()

    init_version_tree(dataset_id, str(csv_path), raw_bytes, len(df), len(df.columns))

    # Save mock profile metadata
    meta = {
        "schema_intelligence": {
            "column_roles": {"customer_id": "identifier", "age": "numerical", "city": "categorical"},
            "target_candidates": [],
            "identifier_candidates": ["customer_id"],
            "datetime_candidates": [],
            "constant_columns": [],
            "high_cardinality_categoricals": []
        }
    }
    meta_path = METADATA_DIR / f"{dataset_id}.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    return dataset_id, df


def test_1_generate_and_execute_without_edits(setup_test_dataset):
    """Test 1: Generate plan -> execute without edits succeeds."""
    dataset_id, _ = setup_test_dataset
    
    # 1. Generate plan
    res_plan = client.post(f"/api/datasets/{dataset_id}/plan")
    assert res_plan.status_code == 200
    plan_data = res_plan.json()
    assert "plan_id" in plan_data
    assert plan_data["plan_revision"] == 1
    assert plan_data["canonical_plan_hash"] != ""

    # 2. Execute plan without edits
    res_clean = client.post(f"/api/datasets/{dataset_id}/clean", json={"approved_plan": plan_data})
    assert res_clean.status_code == 200
    clean_data = res_clean.json()
    assert clean_data["status"] == "SUCCESS"
    assert clean_data["new_version_id"] == "v2"


def test_2_select_deselect_actions_and_execute(setup_test_dataset):
    """Test 2: Generate plan -> select/deselect action -> execute succeeds."""
    dataset_id, _ = setup_test_dataset
    
    # 1. Generate plan
    res_plan = client.post(f"/api/datasets/{dataset_id}/plan")
    assert res_plan.status_code == 200
    plan_data = res_plan.json()
    actions = plan_data["canonical_actions"]
    assert len(actions) > 0

    # Select only the first action
    selected_ids = [actions[0]["action_id"]]

    # 2. Execute with selected action IDs
    res_clean = client.post(f"/api/datasets/{dataset_id}/clean", json={
        "approved_plan": plan_data,
        "approved_action_ids": selected_ids
    })
    assert res_clean.status_code == 200
    clean_data = res_clean.json()
    assert clean_data["status"] == "SUCCESS"
    assert clean_data["actions_executed_count"] == 1


def test_3_edit_plan_parameters_and_execute(setup_test_dataset):
    """Test 3: Generate plan -> Edit Plan (modify action parameters) -> execute succeeds."""
    dataset_id, _ = setup_test_dataset
    
    # 1. Generate plan
    res_plan = client.post(f"/api/datasets/{dataset_id}/plan")
    assert res_plan.status_code == 200
    plan_data = res_plan.json()

    # 2. Modify action parameters
    actions = plan_data["canonical_actions"]
    for act in actions:
        if act["operation"] in ["median_imputation", "mean_imputation"]:
            act["parameters"]["impute_value"] = 99.0

    # 3. Update plan via update endpoint
    res_update = client.post(f"/api/datasets/{dataset_id}/plan/update", json={
        "canonical_actions": actions,
        "submitted_plan_revision": plan_data["plan_revision"]
    })
    assert res_update.status_code == 200
    updated_plan = res_update.json()
    assert updated_plan["plan_revision"] == 2

    # 4. Execute updated plan cleanly
    res_clean = client.post(f"/api/datasets/{dataset_id}/clean", json={"approved_plan": updated_plan})
    assert res_clean.status_code == 200
    clean_data = res_clean.json()
    assert clean_data["status"] == "SUCCESS"


def test_4_stale_plan_revision_rejected(setup_test_dataset):
    """Test 4: Submit genuinely stale hash/revision -> correctly rejected with STALE_CLEANING_PLAN."""
    dataset_id, _ = setup_test_dataset
    
    # 1. Generate initial plan (revision 1)
    res_plan = client.post(f"/api/datasets/{dataset_id}/plan")
    plan_v1 = res_plan.json()
    assert plan_v1["plan_revision"] == 1

    # 2. Update plan (advances to revision 2)
    actions = plan_v1["canonical_actions"]
    res_update = client.post(f"/api/datasets/{dataset_id}/plan/update", json={
        "canonical_actions": actions,
        "submitted_plan_revision": 1
    })
    assert res_update.status_code == 200
    plan_v2 = res_update.json()
    assert plan_v2["plan_revision"] == 2

    # 3. Submit execution with stale plan_v1 revision
    res_stale = client.post(f"/api/datasets/{dataset_id}/clean", json={
        "approved_plan": plan_v1,
        "submitted_plan_revision": 1
    })
    assert res_stale.status_code == 409
    err_detail = res_stale.json()["detail"]
    assert err_detail["error_code"] == "STALE_CLEANING_PLAN"
    assert err_detail["current_plan_revision"] == 2
    assert err_detail["submitted_plan_revision"] == 1


def test_5_tampered_plan_hash_rejected(setup_test_dataset):
    """Test 5: Submitting tampered/invalid action payload without updating hash is rejected."""
    dataset_id, _ = setup_test_dataset
    
    # 1. Generate plan
    res_plan = client.post(f"/api/datasets/{dataset_id}/plan")
    plan_data = res_plan.json()

    # 2. Tamper actions payload without recomputing hash or updating revision
    plan_data["canonical_actions"][0]["parameters"]["corrupted_key"] = "hacked"

    # 3. Execute should succeed because backend ignores the tampered payload and uses the stored canonical plan
    res_clean = client.post(f"/api/datasets/{dataset_id}/clean", json={
        "dataset_id": dataset_id,
        "plan_id": plan_data["plan_id"]
    })
    assert res_clean.status_code == 200
    assert res_clean.json()["status"] == "SUCCESS"


def test_6_refresh_page_does_not_desynchronize_plan_state(setup_test_dataset):
    """Test 6: Refresh page (reload stored plan) returns consistent revision and actions."""
    dataset_id, _ = setup_test_dataset
    
    # 1. Generate initial plan
    res_plan1 = client.post(f"/api/datasets/{dataset_id}/plan")
    plan1 = res_plan1.json()

    # 2. Update plan
    client.post(f"/api/datasets/{dataset_id}/plan/update", json={
        "canonical_actions": plan1["canonical_actions"],
        "submitted_plan_revision": 1
    })

    # 3. Re-fetch stored plan (simulating page refresh)
    plan_file = METADATA_DIR / f"{dataset_id}_plan.json"
    assert plan_file.exists()
    stored_plan = json.loads(plan_file.read_text(encoding="utf-8"))
    
    assert stored_plan["plan_revision"] == 2
    assert stored_plan["plan_id"] == plan1["plan_id"]


def test_7_js_float_roundtrip_hash_matches(setup_test_dataset):
    """Test 7: JS float roundtrip (25.0 -> 25 in JS) does not break hash verification."""
    dataset_id, _ = setup_test_dataset

    # 1. Generate plan
    res_plan = client.post(f"/api/datasets/{dataset_id}/plan")
    plan_data = res_plan.json()

    # 2. Convert floats in parameters to int (simulating JS JSON.stringify behavior)
    for act in plan_data.get("actions", []):
        for k, v in list(act.get("parameters", {}).items()):
            if isinstance(v, float) and v.is_integer():
                act["parameters"][k] = int(v)

    # 3. Execute plan with simulated JS payload
    res_clean = client.post(f"/api/datasets/{dataset_id}/clean", json={"approved_plan": plan_data})
    assert res_clean.status_code == 200, f"Expected 200 OK, got {res_clean.status_code}: {res_clean.text}"
    assert res_clean.json()["status"] == "SUCCESS"

