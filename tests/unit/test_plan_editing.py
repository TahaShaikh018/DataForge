import pytest
import pandas as pd
from backend.rules.models import PreparationPlan, ActionItem, RiskLevel
from backend.rules.rule_engine import generate_plan_hash
from backend.transformations.executor import execute_cleaning_plan

def test_execute_user_modified_cleaning_plan(tmp_path, monkeypatch):
    df_src = pd.DataFrame({
        "col_a": [1.0, 2.0, None, 4.0, 5.0],
        "col_b": ["x", "y", "z", "w", "v"]
    })
    
    # Store initial dataset version
    from backend.versioning.manager import init_version_tree
    dataset_id = "ds_user_plan_test"
    raw_file = tmp_path / "source.csv"
    raw_file.write_text(df_src.to_csv(index=False), encoding="utf-8")
    file_bytes = raw_file.read_bytes()
    tree = init_version_tree(dataset_id, str(raw_file), file_bytes, len(df_src), len(df_src.columns))
    ver_id = tree.current_version_id

    # Build initial plan
    initial_actions = [
        ActionItem(
            action_id="act_001",
            rule_id="RULE_NUMERICAL_MISSING_MEDIAN",
            column="col_a",
            target_columns=["col_a"],
            issue="missing_values",
            operation="median_imputation",
            reason="Initial plan median imputation",
            risk=RiskLevel.SAFE,
            requires_approval=False,
            parameters={"impute_value": 3.0},
            expected_effect="Fills missing col_a with 3.0"
        )
    ]
    
    plan_id = "plan_user_edit_001"
    stored_hash = generate_plan_hash(initial_actions)
    stored_plan = PreparationPlan(
        plan_id=plan_id,
        dataset_id=dataset_id,
        source_version_id=ver_id,
        engine_version="1.0",
        canonical_plan_hash=stored_hash,
        canonical_actions=initial_actions
    )

    # User modifies plan: changes strategy to constant value 99.0 and adds custom drop_column action
    user_modified_actions = [
        ActionItem(
            action_id="act_001",
            rule_id="RULE_NUMERICAL_MISSING_CUSTOM",
            column="col_a",
            target_columns=["col_a"],
            issue="missing_values",
            operation="constant_imputation",
            reason="User modified: Constant fill with 99.0",
            risk=RiskLevel.SAFE,
            requires_approval=False,
            parameters={"impute_value": 99.0},
            expected_effect="Fills missing col_a with 99.0"
        ),
        ActionItem(
            action_id="act_002",
            rule_id="RULE_USER_CUSTOM_DROP_COLUMN",
            column="col_b",
            target_columns=["col_b"],
            issue="user_custom",
            operation="drop_column",
            reason="User added: Drop col_b",
            risk=RiskLevel.HIGH_RISK,
            requires_approval=True,
            parameters={},
            expected_effect="Drops col_b"
        )
    ]

    approved_hash = generate_plan_hash(user_modified_actions)
    approved_plan = PreparationPlan(
        plan_id=plan_id,
        dataset_id=dataset_id,
        source_version_id=ver_id,
        engine_version="1.0",
        canonical_plan_hash=approved_hash,
        canonical_actions=user_modified_actions
    )

    # Execute saved plan with approved action IDs ["act_001", "act_002"]
    new_ver_id, audit_logs = execute_cleaning_plan(
        dataset_id=dataset_id,
        approved_plan=approved_plan,
        stored_plan=approved_plan, # simulating the plan was saved
        approved_action_ids=["act_001", "act_002"]
    )

    assert new_ver_id is not None
    assert len(audit_logs) == 1

    # Verify transformation result on actual DataFrame
    from backend.versioning.manager import load_version_dataframe
    df_out, _ = load_version_dataframe(dataset_id, new_ver_id)

    assert "col_b" not in df_out.columns  # Drop column executed
    assert df_out["col_a"].iloc[2] == 99.0  # Custom impute value 99.0 executed
