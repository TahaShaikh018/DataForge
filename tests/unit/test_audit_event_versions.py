import os
import pytest
import pandas as pd
from backend.versioning.manager import init_version_tree
from backend.transformations.executor import execute_cleaning_plan
from backend.rules.models import PreparationPlan, ActionItem, RiskLevel

def test_cleaning_plan_execution_audit_versions(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.STORAGE_DIR", tmp_path / "data")
    monkeypatch.setattr("backend.config.METADATA_DIR", tmp_path / "metadata")
    os.makedirs(tmp_path / "data", exist_ok=True)
    os.makedirs(tmp_path / "metadata", exist_ok=True)

    df = pd.DataFrame({"col_a": [1, 2, 2, 4]})
    dataset_id = "ds_test_versions"
    raw_file = tmp_path / "source.csv"
    raw_file.write_text(df.to_csv(index=False), encoding="utf-8")
    tree = init_version_tree(dataset_id, str(raw_file), raw_file.read_bytes(), len(df), len(df.columns))
    v1_id = tree.current_version_id

    action = ActionItem(
        action_id="act_001",
        rule_id="remove_duplicates",
        action_type="row_removal",
        target_columns=[],
        parameters={},
        risk=RiskLevel.REVIEW,
        description="Remove exact duplicates",
        issue="duplicate_rows",
        operation="remove_exact_duplicates",
        reason="Has duplicates",
        requires_approval=True,
        expected_effect="Drops duplicate rows",
        evidence={"duplicate_rows_count": 1}
    )

    plan = PreparationPlan(
        plan_id="test_plan",
        dataset_id=dataset_id,
        source_version_id=v1_id,
        engine_version="1.0",
        canonical_plan_hash="fake_hash",
        canonical_actions=[action]
    )

    v2_id, audit_logs = execute_cleaning_plan(
        dataset_id=dataset_id,
        approved_plan=plan,
        stored_plan=plan,
        approved_action_ids=["act_001"]
    )

    assert v2_id is not None
    assert len(audit_logs) == 1
    
    audit_event = audit_logs[0]
    
    # Regression assertions: v1 -> v2 correctly populated
    assert audit_event.source_version_id == v1_id
    assert audit_event.input_version_id == v1_id
    assert audit_event.output_version_id == v2_id
    
    # Ensure removed rows is correctly mapped and affected_cells is 0 
    assert audit_event.removed_rows == 1
    assert audit_event.affected_cells == 0
