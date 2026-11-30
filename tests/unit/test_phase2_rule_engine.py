import pandas as pd
from backend.profiling.schema_detector import classify_dataset_schema
from backend.rules.rule_engine import build_preparation_plan, generate_plan_hash
from backend.rules.models import RiskLevel
from backend.validation.post_validator import validate_post_transformation

def test_rule_engine_plan_generation():
    df = pd.DataFrame({
        "user_id": ["u1", "u1", "u2", "u3"], # dup key
        "age": [25.0, None, 35.0, 45.0],      # missing value
        "name": [" Alice ", "Bob", "Charlie", "David"] # whitespace
    })
    schema_info = classify_dataset_schema(df)
    plan = build_preparation_plan(df, schema_info, "ds_test_plan", "v1")
    
    assert plan.dataset_id == "ds_test_plan"
    assert len(plan.canonical_actions) >= 2
    assert plan.canonical_plan_hash == generate_plan_hash(plan.canonical_actions)
    
    # Check risk classification of duplicate key action
    dup_act = next((a for a in plan.canonical_actions if a.operation == "flag_duplicate_keys"), None)
    assert dup_act is not None
    assert dup_act.risk == RiskLevel.REVIEW
    assert dup_act.requires_approval is True

def test_post_validator_fails_on_row_mismatch():
    df_before = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
    df_after = pd.DataFrame({"a": [1, 2, 3]}) # Unexpected 2 row drop without approved action
    
    val_res = validate_post_transformation(df_before, df_after, [])
    assert val_res.is_valid is False
    assert "Row count mismatch" in val_res.errors[0]
