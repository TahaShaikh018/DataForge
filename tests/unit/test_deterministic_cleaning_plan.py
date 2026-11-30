import pytest
import json
import pandas as pd
import numpy as np
from pathlib import Path
from fastapi.testclient import TestClient

from backend.main import app
from backend.versioning.manager import init_version_tree, load_version_dataframe
from backend.config import METADATA_DIR
from backend.rules.rule_engine import generate_plan_hash
from backend.rules.models import PlanStatus

client = TestClient(app)

@pytest.fixture
def setup_dataset_fixture(tmp_path):
    def _create_dataset(ds_id: str):
        df = pd.DataFrame({
            "customer_id": [f"ID_{i}" for i in range(10)] + ["ID_0"], # 1 exact duplicate
            "age": [25.0, 30.0, np.nan, 45.0, 50.0] * 2 + [25.0],
            "city": [" NYC ", " LA", "NYC", "Chicago ", "  "] * 2 + [" NYC "]
        })
        csv_path = tmp_path / f"{ds_id}_raw.csv"
        df.to_csv(csv_path, index=False)
        with open(csv_path, "rb") as f:
            raw_bytes = f.read()

        init_version_tree(ds_id, str(csv_path), raw_bytes, len(df), len(df.columns))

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
        meta_path = METADATA_DIR / f"{ds_id}.json"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return ds_id
    return _create_dataset


def test_scenario_a_generate_and_execute_without_modification(setup_dataset_fixture):
    """Scenario A: Generate -> Execute using plan_id without modification -> Must succeed."""
    ds_id = setup_dataset_fixture("ds_test_a")
    
    # 1. Generate plan
    res_plan = client.post(f"/api/datasets/{ds_id}/plan")
    assert res_plan.status_code == 200
    plan = res_plan.json()
    plan_id = plan["plan_id"]
    assert plan_id is not None

    # 2. Execute using dataset_id and plan_id
    res_clean = client.post(f"/api/datasets/{ds_id}/clean", json={
        "dataset_id": ds_id,
        "plan_id": plan_id
    })
    assert res_clean.status_code == 200
    clean_data = res_clean.json()
    assert clean_data["status"] == "SUCCESS"
    assert clean_data["new_version_id"] == "v2"


def test_scenario_b_generate_reload_page_execute(setup_dataset_fixture):
    """Scenario B: Generate -> Reload page (reload stored plan) -> Execute using plan_id -> Must succeed."""
    ds_id = setup_dataset_fixture("ds_test_b")
    
    # 1. Generate plan
    res_plan = client.post(f"/api/datasets/{ds_id}/plan")
    plan = res_plan.json()
    plan_id = plan["plan_id"]

    # 2. Simulate page reload by reading stored plan from disk
    plan_file = METADATA_DIR / f"{plan_id}.json"
    assert plan_file.exists()
    stored_plan = json.loads(plan_file.read_text(encoding="utf-8"))
    assert stored_plan["plan_id"] == plan_id

    # 3. Execute using reloaded plan_id
    res_clean = client.post(f"/api/datasets/{ds_id}/clean", json={
        "dataset_id": ds_id,
        "plan_id": plan_id
    })
    assert res_clean.status_code == 200
    assert res_clean.json()["status"] == "SUCCESS"




def test_scenario_e_change_checkbox_execute_without_saving(setup_dataset_fixture):
    """Scenario E: Generate -> Change selected actions / set status MODIFIED_UNSAVED -> Execute without saving -> Rejected."""
    ds_id = setup_dataset_fixture("ds_test_e")
    
    res_plan = client.post(f"/api/datasets/{ds_id}/plan")
    plan = res_plan.json()

    # Mark plan as MODIFIED_UNSAVED in backend
    plan_file = METADATA_DIR / f"{ds_id}_plan.json"
    plan_data = json.loads(plan_file.read_text(encoding="utf-8"))
    plan_data["status"] = PlanStatus.MODIFIED_UNSAVED.value
    plan_file.write_text(json.dumps(plan_data), encoding="utf-8")
    (METADATA_DIR / f"{plan['plan_id']}.json").write_text(json.dumps(plan_data), encoding="utf-8")

    res_clean = client.post(f"/api/datasets/{ds_id}/clean", json={
        "dataset_id": ds_id,
        "plan_id": plan["plan_id"]
    })
    assert res_clean.status_code == 400
    assert "Save/Regenerate Plan" in res_clean.json()["detail"] or "changed" in res_clean.json()["detail"].lower()


def test_scenario_f_change_checkbox_save_regenerate_execute(setup_dataset_fixture):
    """Scenario F: Generate -> Change checkbox -> Save/Regenerate -> Execute -> Must succeed."""
    ds_id = setup_dataset_fixture("ds_test_f")
    
    # 1. Generate initial plan
    res_plan = client.post(f"/api/datasets/{ds_id}/plan")
    plan = res_plan.json()
    action_ids = [a["action_id"] for a in plan["canonical_actions"]]
    assert len(action_ids) > 1

    # 2. Deselect one action and call update
    subset_ids = action_ids[:1]
    res_update = client.post(f"/api/datasets/{ds_id}/plan/update", json={
        "dataset_id": ds_id,
        "plan_id": plan["plan_id"],
        "selected_action_ids": subset_ids,
        "submitted_plan_revision": plan["plan_revision"]
    })
    assert res_update.status_code == 200
    updated_plan = res_update.json()
    assert updated_plan["status"] == "SAVED_REGENERATED"
    assert updated_plan["plan_revision"] == 2

    # 3. Execute saved regenerated plan
    res_clean = client.post(f"/api/datasets/{ds_id}/clean", json={
        "dataset_id": ds_id,
        "plan_id": updated_plan["plan_id"]
    })
    assert res_clean.status_code == 200
    clean_data = res_clean.json()
    assert clean_data["status"] == "SUCCESS"
    assert clean_data["actions_executed_count"] == 1




def test_scenario_i_execute_twice_idempotency(setup_dataset_fixture):
    """Scenario I: Generate -> Execute twice -> Must be safely handled / idempotent."""
    ds_id = setup_dataset_fixture("ds_test_i")
    
    res_plan = client.post(f"/api/datasets/{ds_id}/plan")
    plan = res_plan.json()

    # First execution
    res1 = client.post(f"/api/datasets/{ds_id}/clean", json={
        "dataset_id": ds_id,
        "plan_id": plan["plan_id"]
    })
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["status"] == "SUCCESS"
    new_v1 = data1["new_version_id"]

    # Second execution (same plan)
    res2 = client.post(f"/api/datasets/{ds_id}/clean", json={
        "dataset_id": ds_id,
        "plan_id": plan["plan_id"]
    })
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["status"] == "SUCCESS"
    assert data2["new_version_id"] == new_v1
    assert "already been executed" in data2.get("message", "")


def test_scenario_j_two_plans_different_datasets_isolated(setup_dataset_fixture):
    """Scenario J: Two plans for different datasets -> Must not cross-execute or share hashes."""
    ds_id_1 = setup_dataset_fixture("ds_test_j1")
    ds_id_2 = setup_dataset_fixture("ds_test_j2")

    plan1 = client.post(f"/api/datasets/{ds_id_1}/plan").json()
    plan2 = client.post(f"/api/datasets/{ds_id_2}/plan").json()

    assert plan1["plan_id"] != plan2["plan_id"]

    # Attempting to execute plan1 against ds_id_2 must be rejected
    res_cross = client.post(f"/api/datasets/{ds_id_2}/clean", json={
        "dataset_id": ds_id_2,
        "plan_id": plan1["plan_id"]
    })
    assert res_cross.status_code == 400
    assert "belongs to another dataset" in res_cross.json()["detail"].lower()


def test_scenario_k_tampered_persisted_plan(setup_dataset_fixture):
    """Scenario F (Tampered persisted plan): modify persisted canonical plan on server without updating hash -> REJECT due to server-side integrity failure."""
    ds_id = setup_dataset_fixture("ds_test_k")
    
    res_plan = client.post(f"/api/datasets/{ds_id}/plan")
    plan = res_plan.json()

    # Tamper persisted plan file on disk directly
    plan_file = METADATA_DIR / f"{plan['plan_id']}.json"
    plan_data = json.loads(plan_file.read_text(encoding="utf-8"))
    plan_data["canonical_actions"][0]["parameters"]["corrupted"] = "tampered_value"
    plan_file.write_text(json.dumps(plan_data), encoding="utf-8")
    (METADATA_DIR / f"{ds_id}_plan.json").write_text(json.dumps(plan_data), encoding="utf-8")

    res_clean = client.post(f"/api/datasets/{ds_id}/clean", json={
        "dataset_id": ds_id,
        "plan_id": plan["plan_id"]
    })
    assert res_clean.status_code == 400
    assert "altered" in res_clean.json()["detail"].lower()
