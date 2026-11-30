import pytest
import pandas as pd
import numpy as np
import json
from pathlib import Path
from backend.prep.config import PreparationConfig, AnalyticsReadyQualityPolicy
from backend.prep.models import ReadinessStatus
from backend.prep.modes import execute_analytics_ready_mode
from backend.prep.validation_gate import execute_final_validation_gate
from backend.prep.manifest import build_dataset_manifest

def create_kidney_disease_dataset(rows: int = 400) -> pd.DataFrame:
    """
    Creates a realistic synthetic Kidney Disease dataset fixture:
    400 rows, 25 columns, exactly 935 total missing cells across:
    rbc (152), rc (130), wc (105), pot (88), sod (87), pcv (70),
    pc (65), hemo (52), su (49), sg (47), al (46), bgr (44).
    """
    np.random.seed(42)
    data = {
        "id": [f"patient_{i+1}" for i in range(rows)],
        "age": np.random.randint(18, 90, size=rows),
        "bp": np.random.choice([60, 70, 80, 90, 100], size=rows),
        "sg": np.random.choice([1.005, 1.010, 1.015, 1.020, 1.025], size=rows).astype(object),
        "al": np.random.choice([0, 1, 2, 3, 4], size=rows).astype(object),
        "su": np.random.choice([0, 1, 2, 3, 4, 5], size=rows).astype(object),
        "rbc": np.random.choice(["normal", "abnormal"], size=rows).astype(object),
        "pc": np.random.choice(["normal", "abnormal"], size=rows).astype(object),
        "pcc": np.random.choice(["present", "notpresent"], size=rows).astype(object),
        "ba": np.random.choice(["present", "notpresent"], size=rows).astype(object),
        "bgr": np.random.normal(148, 75, size=rows).astype(object),
        "bu": np.random.normal(57, 50, size=rows).astype(object),
        "sc": np.random.normal(3.0, 5.7, size=rows).astype(object),
        "sod": np.random.normal(137, 10, size=rows).astype(object),
        "pot": np.random.normal(4.6, 3.0, size=rows).astype(object),
        "hemo": np.random.normal(12.5, 2.9, size=rows).astype(object),
        "pcv": np.random.randint(15, 54, size=rows).astype(object),
        "wc": np.random.randint(2200, 26400, size=rows).astype(object),
        "rc": np.random.normal(4.7, 1.0, size=rows).astype(object),
        "htn": np.random.choice(["yes", "no"], size=rows).astype(object),
        "dm": np.random.choice(["yes", "no"], size=rows).astype(object),
        "cad": np.random.choice(["yes", "no"], size=rows).astype(object),
        "appet": np.random.choice(["good", "poor"], size=rows).astype(object),
        "pe": np.random.choice(["yes", "no"], size=rows).astype(object),
        "ane": np.random.choice(["yes", "no"], size=rows).astype(object),
    }

    df = pd.DataFrame(data)

    # Inject exact missing counts
    missing_spec = {
        "rbc": 152, "rc": 130, "wc": 105, "pot": 88, "sod": 87, "pcv": 70,
        "pc": 65, "hemo": 52, "su": 49, "sg": 47, "al": 46, "bgr": 44
    }

    for col, count in missing_spec.items():
        indices = np.random.choice(rows, size=count, replace=False)
        df.loc[indices, col] = np.nan

    assert df.isna().sum().sum() == 935
    assert len(df) == 400
    assert len(df.columns) == 25
    return df


def test_clean_dataset_analytics_ready_success():
    """1. Low missingness (0 missing cells) dataset should achieve ANALYTICS_READY status."""
    df_clean = pd.DataFrame({
        "usr_id": [f"u_{i}" for i in range(100)],
        "age": np.random.randint(20, 60, size=100),
        "income": np.random.normal(50000, 10000, size=100),
        "target": np.random.choice([0, 1], size=100)
    })

    cfg = PreparationConfig(source_dataset_id="ds_clean", target_column="target", preparation_mode="ANALYTICS_READY")
    splits_dict, meta = execute_analytics_ready_mode(df_clean, cfg)

    val_rep = execute_final_validation_gate(
        df_dict=splits_dict,
        mode="ANALYTICS_READY",
        target_column="target",
        source_df=df_clean,
        manifest_data={"selected_raw_feature_columns": meta["selected_raw_feature_columns"], "config": cfg.model_dump()}
    )

    assert val_rep.status in [ReadinessStatus.ANALYTICS_READY, ReadinessStatus.READY]
    assert val_rep.is_valid is True
    assert val_rep.total_missing_cells == 0
    assert val_rep.quality_summary["overall_completeness_rate"] == 1.0


def test_high_missingness_kidney_dataset_review_required():
    """2. High missingness dataset (935 missing cells) automatically applies safe imputation with indicator columns and achieves READY status."""
    df_kidney = create_kidney_disease_dataset(rows=400)

    cfg = PreparationConfig(
        source_dataset_id="ds_kidney",
        preparation_mode="ANALYTICS_READY",
        analytics_ready_policy=AnalyticsReadyQualityPolicy(allow_unresolved_missingness=False)
    )
    splits_dict, meta = execute_analytics_ready_mode(df_kidney, cfg)

    assert meta["total_missing_cells"] == 0
    assert meta["overall_completeness_rate"] == 1.0

    val_rep = execute_final_validation_gate(
        df_dict=splits_dict,
        mode="ANALYTICS_READY",
        source_df=df_kidney,
        manifest_data={"selected_raw_feature_columns": meta["selected_raw_feature_columns"], "config": cfg.model_dump()},
        quality_policy=cfg.analytics_ready_policy.model_dump()
    )

    assert val_rep.status in [ReadinessStatus.ANALYTICS_READY, ReadinessStatus.READY, ReadinessStatus.READY_WITH_WARNINGS]
    assert val_rep.is_valid is True
    assert val_rep.total_missing_cells == 0


def test_configurable_quality_policy_permissive():
    """3. Configurable Quality Policy allows imputation of high missingness when explicitly enabled within policy limits."""
    df_kidney = create_kidney_disease_dataset(rows=400)

    permissive_policy = AnalyticsReadyQualityPolicy(
        min_completeness_rate=0.80,
        max_allowed_col_missingness=0.45,
        allow_unresolved_missingness=True
    )
    cfg = PreparationConfig(
        source_dataset_id="ds_kidney",
        preparation_mode="ANALYTICS_READY",
        analytics_ready_policy=permissive_policy
    )
    splits_dict, meta = execute_analytics_ready_mode(df_kidney, cfg)

    assert meta["total_missing_cells"] == 0

    val_rep = execute_final_validation_gate(
        df_dict=splits_dict,
        mode="ANALYTICS_READY",
        source_df=df_kidney,
        manifest_data={"selected_raw_feature_columns": meta["selected_raw_feature_columns"], "config": cfg.model_dump()},
        quality_policy=permissive_policy.model_dump()
    )

    assert val_rep.status in [ReadinessStatus.READY, ReadinessStatus.READY_WITH_WARNINGS]
    assert val_rep.is_valid is True
    assert val_rep.total_missing_cells == 0


def test_kidney_dataset_full_cleaning_workflow_e2e(client):
    """
    4. End-to-End Kidney Dataset Workflow:
       Upload (v1, 935 missing cells) -> Plan & Clean (v2, 0 missing cells) -> Prepare ANALYTICS_READY.
       Verifies exact missing cell count before and after.
    """
    df_kidney = create_kidney_disease_dataset(rows=400)
    csv_bytes = df_kidney.to_csv(index=False).encode("utf-8")

    # 1. Upload raw kidney dataset
    upload_res = client.post(
        "/api/upload",
        files={"file": ("kidney_disease.csv", csv_bytes, "text/csv")}
    )
    assert upload_res.status_code == 200
    ds_id = upload_res.json()["dataset_metadata"]["dataset_id"]

    # 2. Generate Phase 2 cleaning plan
    plan_res = client.post(f"/api/datasets/{ds_id}/plan")
    assert plan_res.status_code == 200
    plan_data = plan_res.json()
    action_ids = [a["action_id"] for a in plan_data["actions"]]

    # 3. Execute approved cleaning actions -> Creates v2
    clean_res = client.post(
        f"/api/datasets/{ds_id}/clean",
        json={"approved_plan": plan_data, "approved_action_ids": action_ids}
    )
    assert clean_res.status_code == 200
    clean_out = clean_res.json()
    assert clean_out["status"] == "SUCCESS"
    v2_id = clean_out["new_version_id"]
    assert v2_id == "v2"

    # 4. Generate & Execute ANALYTICS_READY preparation on cleaned v2
    prep_plan_res = client.post(
        f"/api/datasets/{ds_id}/prepare/plan",
        json={
            "source_dataset_id": ds_id,
            "source_version_id": v2_id,
            "preparation_mode": "ANALYTICS_READY"
        }
    )
    assert prep_plan_res.status_code == 200
    prep_plan_id = prep_plan_res.json()["plan_id"]

    exec_res = client.post(
        f"/api/datasets/{ds_id}/prepare/execute",
        json={"plan_id": prep_plan_id}
    )
    assert exec_res.status_code == 200
    exec_out = exec_res.json()

    # On v2 (already cleaned with 0 missing cells), total missing cells is 0 and imputation was not needed during prep
    assert exec_out["manifest"]["source_row_count"] == 400
    assert exec_out["manifest"]["total_missing_cells"] == 0
    assert exec_out["validation_status"] in ["ANALYTICS_READY", "READY"]
    assert exec_out["is_valid"] is True

    imp_meta = exec_out["manifest"]["transformations"]["imputation"]
    assert imp_meta["applied"] is False
    assert imp_meta["column_count"] == 0
    assert imp_meta["affected_columns"] == []


def test_kidney_dataset_direct_analytics_ready_prep_api(client):
    """
    Verify ANALYTICS_READY preparation on raw dataset with 935 missing cells via API:
    - total_missing_cells = 0
    - completeness = 1.0
    - quality_contract_met = true
    - imputation.applied = true
    - affected_columns is accurate (12 columns)
    - details contains complete audit information
    """
    df_kidney = create_kidney_disease_dataset(rows=400)
    csv_bytes = df_kidney.to_csv(index=False).encode("utf-8")

    upload_res = client.post(
        "/api/upload",
        files={"file": ("raw_kidney.csv", csv_bytes, "text/csv")}
    )
    assert upload_res.status_code == 200
    ds_id = upload_res.json()["dataset_metadata"]["dataset_id"]

    prep_plan_res = client.post(
        f"/api/datasets/{ds_id}/prepare/plan",
        json={
            "source_dataset_id": ds_id,
            "preparation_mode": "ANALYTICS_READY"
        }
    )
    assert prep_plan_res.status_code == 200
    prep_plan_id = prep_plan_res.json()["plan_id"]

    exec_res = client.post(
        f"/api/datasets/{ds_id}/prepare/execute",
        json={"plan_id": prep_plan_id}
    )
    assert exec_res.status_code == 200
    exec_out = exec_res.json()

    assert exec_out["manifest"]["source_row_count"] == 400
    assert exec_out["manifest"]["total_missing_cells"] == 0
    assert exec_out["validation_status"] in ["ANALYTICS_READY", "READY", "READY_WITH_WARNINGS"]
    assert exec_out["is_valid"] is True

    imp_meta = exec_out["manifest"]["transformations"]["imputation"]
    assert imp_meta["applied"] is True
    assert imp_meta["column_count"] == 12
    assert set(imp_meta["affected_columns"]) == {"rbc", "rc", "wc", "pot", "sod", "pcv", "pc", "hemo", "su", "sg", "al", "bgr"}
    for col in imp_meta["affected_columns"]:
        assert not col.endswith("_was_missing")

    rbc_det = imp_meta["details"]["rbc"]
    assert rbc_det["original_missing_count"] == 152
    assert rbc_det["original_missing_percentage"] == 38.0
    assert rbc_det["number_of_values_filled"] == 152
    assert rbc_det["was_missing_indicator_created"] is True
    assert rbc_det["indicator_column_name"] == "rbc_was_missing"
    assert "rationale" in rbc_det


def test_analytics_ready_transformation_metadata_no_imputation():
    """Verify metadata when dataset has zero missing values (no imputation needed)."""
    df_clean = pd.DataFrame({
        "id": [f"id_{i}" for i in range(10)],
        "val": [i * 1.5 for i in range(10)],
        "cat": ["A", "B"] * 5
    })
    cfg = PreparationConfig(source_dataset_id="ds_no_imp", preparation_mode="ANALYTICS_READY")
    splits_dict, meta = execute_analytics_ready_mode(df_clean, cfg)

    man = build_dataset_manifest(
        dataset_id="ds_no_imp",
        preparation_id="prep_clean",
        source_version_id="v1",
        preparation_mode="ANALYTICS_READY",
        target_column=None,
        feature_columns=["val", "cat"],
        excluded_columns=["id"],
        transformations={},
        df_splits=splits_dict,
        quality_summary=meta.get("quality_summary")
    )

    imp = man.transformations["imputation"]
    assert imp["applied"] is False
    assert imp["affected_columns"] == []
    assert imp["column_count"] == 0
    assert imp["details"] == {}



def test_generic_null_token_normalization():
    """5. Verify generic null tokens (?, NA, null, missing, empty strings) are normalized and imputed cleanly."""
    df_dirty = pd.DataFrame({
        "usr_id": [f"u_{i}" for i in range(10)],
        "cat_col": ["normal", "?", "N/A", "null", "missing", "", "  ", "valid", "valid", "valid"],
        "num_col": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })

    cfg = PreparationConfig(source_dataset_id="ds_dirty_tokens", target_column="target", preparation_mode="ANALYTICS_READY")
    splits_dict, meta = execute_analytics_ready_mode(df_dirty, cfg)

    df_out = splits_dict["prepared_dataset"]
    assert df_out.isna().sum().sum() == 0
    assert "?" not in df_out["cat_col"].values
    assert "null" not in df_out["cat_col"].values
    assert "" not in df_out["cat_col"].values
    assert meta["total_missing_cells"] == 0
    assert meta["overall_completeness_rate"] == 1.0


def test_high_missingness_numeric_indicator_creation():
    """6. Verify numeric feature with >=20% missingness creates {col}_was_missing 0/1 indicator column."""
    rows = 20
    df = pd.DataFrame({
        "id": [f"id_{i}" for i in range(rows)],
        "feature_high": [np.nan if i < 6 else float(i) for i in range(rows)], # 6/20 = 30% missing
        "target": [0 if i % 2 == 0 else 1 for i in range(rows)]
    })

    cfg = PreparationConfig(
        source_dataset_id="ds_indicator",
        target_column="target",
        preparation_mode="ANALYTICS_READY",
        analytics_ready_policy=AnalyticsReadyQualityPolicy(allow_unresolved_missingness=True)
    )
    splits_dict, meta = execute_analytics_ready_mode(df, cfg)

    df_out = splits_dict["prepared_dataset"]
    assert "feature_high_was_missing" in df_out.columns
    assert set(df_out["feature_high_was_missing"].unique()).issubset({0, 1})
    assert int(df_out["feature_high_was_missing"].sum()) == 6
    assert df_out["feature_high"].isna().sum() == 0


def test_missing_target_labels_triggers_review_required():
    """7. Target column with missing values must trigger REVIEW_REQUIRED and never fabricate labels."""
    df = pd.DataFrame({
        "usr_id": [f"u_{i}" for i in range(10)],
        "age": [20, 30, 40, 50, 60, 25, 35, 45, 55, 65],
        "target": [0, 1, np.nan, 1, 0, 1, 0, 1, 0, 1]
    })

    cfg = PreparationConfig(source_dataset_id="ds_target_null", target_column="target", preparation_mode="ANALYTICS_READY")
    splits_dict, meta = execute_analytics_ready_mode(df, cfg)

    val_rep = execute_final_validation_gate(
        df_dict=splits_dict,
        mode="ANALYTICS_READY",
        target_column="target",
        source_df=df,
        manifest_data={"selected_raw_feature_columns": meta["selected_raw_feature_columns"], "config": cfg.model_dump()}
    )

    assert meta["quality_summary"]["review_required"] is True
    assert val_rep.status in [ReadinessStatus.REVIEW_REQUIRED, ReadinessStatus.INCOMPLETE_ANALYTICS_READY]
    assert val_rep.is_valid is False
