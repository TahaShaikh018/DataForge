import json
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, HTTPException, status, BackgroundTasks
from pydantic import BaseModel
from backend.config import METADATA_DIR
from backend.versioning.manager import get_lineage_tree, load_version_dataframe
from backend.rules.models import PreparationPlan, ActionItem
from backend.rules.rule_engine import build_preparation_plan
from backend.transformations.executor import execute_cleaning_plan, BindingPlanMismatchError, TransformationExecutionError
from backend.transformations.audit_log import get_dataset_audit_logs

router = APIRouter(prefix="/api/datasets", tags=["cleaning"])

from datetime import datetime

def run_background_eda(dataset_id: str, version_id: str):
    try:
        from backend.versioning.manager import load_version_dataframe
        from backend.eda.report import run_full_eda
        from backend.eda.storage import save_eda_report
        df, ver = load_version_dataframe(dataset_id, version_id)
        report = run_full_eda(df=df, dataset_id=dataset_id, target_column=None, dataset_version=ver.version_id)
        save_eda_report(dataset_id, report)
    except Exception as e:
        print(f"Background EDA failed for {dataset_id} v{version_id}: {e}")

class CleanRequest(BaseModel):
    dataset_id: Optional[str] = None
    plan_id: Optional[str] = None
    approved_plan: Optional[PreparationPlan] = None
    approved_action_ids: Optional[List[str]] = None
    submitted_plan_revision: Optional[int] = None

class UpdatePlanRequest(BaseModel):
    plan_id: Optional[str] = None
    canonical_actions: Optional[List[ActionItem]] = None
    selected_action_ids: Optional[List[str]] = None
    submitted_plan_revision: Optional[int] = None

@router.post("/{dataset_id}/plan")
async def generate_cleaning_plan(dataset_id: str, version_id: Optional[str] = None):
    try:
        df, ver = load_version_dataframe(dataset_id, version_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to load dataset: {str(e)}")

    meta_path = METADATA_DIR / f"{dataset_id}.json"
    if not meta_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset profile metadata missing.")
        
    with open(meta_path, "r", encoding="utf-8") as f:
        profile_data = json.load(f)
        
    schema_info = profile_data["schema_intelligence"]
    
    plan = build_preparation_plan(df, schema_info, dataset_id, ver.version_id)
    
    # Store generated plan server-side as source of truth by dataset_id and plan_id
    plan_json = plan.model_dump_json(indent=2, exclude={"actions", "plan_hash"})
    plan_path = METADATA_DIR / f"{dataset_id}_plan.json"
    plan_id_path = METADATA_DIR / f"{plan.plan_id}.json"
    
    with open(plan_path, "w", encoding="utf-8") as f:
        f.write(plan_json)
    with open(plan_id_path, "w", encoding="utf-8") as f:
        f.write(plan_json)

    return plan

@router.post("/{dataset_id}/plan/update")
async def update_cleaning_plan(dataset_id: str, req: UpdatePlanRequest):
    """Updates cleaning plan actions or action selections and increments plan revision cleanly."""
    plan_path = None
    if req.plan_id and (METADATA_DIR / f"{req.plan_id}.json").exists():
        plan_path = METADATA_DIR / f"{req.plan_id}.json"
    else:
        plan_path = METADATA_DIR / f"{dataset_id}_plan.json"

    if not plan_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No active preparation plan found for dataset.")

    with open(plan_path, "r", encoding="utf-8") as f:
        stored_plan_dict = json.load(f)
    stored_plan = PreparationPlan(**stored_plan_dict)

    if stored_plan.dataset_id != dataset_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cleaning plan belongs to another dataset.")

    if req.submitted_plan_revision is not None and req.submitted_plan_revision < stored_plan.plan_revision:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "STALE_CLEANING_PLAN",
                "message": f"Submitted plan revision ({req.submitted_plan_revision}) is behind current stored plan revision ({stored_plan.plan_revision}).",
                "current_plan_revision": stored_plan.plan_revision,
                "submitted_plan_revision": req.submitted_plan_revision
            }
        )

    if req.canonical_actions is not None:
        stored_plan.canonical_actions = req.canonical_actions

    if req.selected_action_ids is not None:
        stored_plan.selected_action_ids = req.selected_action_ids

    from backend.rules.models import PlanStatus
    from backend.rules.rule_engine import generate_plan_hash, generate_selected_actions_hash

    stored_plan.plan_revision += 1
    stored_plan.updated_at = datetime.utcnow().isoformat()
    stored_plan.status = PlanStatus.SAVED_REGENERATED
    stored_plan.canonical_plan_hash = generate_plan_hash(
        stored_plan.canonical_actions,
        revision=stored_plan.plan_revision
    )
    stored_plan.selected_actions_hash = generate_selected_actions_hash(stored_plan.selected_action_ids)

    plan_json = stored_plan.model_dump_json(indent=2)
    with open(METADATA_DIR / f"{dataset_id}_plan.json", "w", encoding="utf-8") as f:
        f.write(plan_json)
    with open(METADATA_DIR / f"{stored_plan.plan_id}.json", "w", encoding="utf-8") as f:
        f.write(plan_json)

    return stored_plan

@router.post("/{dataset_id}/clean")
async def execute_cleaning(dataset_id: str, background_tasks: BackgroundTasks, req: CleanRequest = CleanRequest()):
    # 1. Determine target plan file
    target_plan_id = req.plan_id or (req.approved_plan.plan_id if req.approved_plan else None)
    plan_path = None
    if target_plan_id and target_plan_id not in ("", "string") and (METADATA_DIR / f"{target_plan_id}.json").exists():
        plan_path = METADATA_DIR / f"{target_plan_id}.json"
    else:
        plan_path = METADATA_DIR / f"{dataset_id}_plan.json"

    if not plan_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Cleaning plan not found for dataset. Generate a plan first."
        )

    with open(plan_path, "r", encoding="utf-8") as f:
        stored_plan_dict = json.load(f)
    stored_plan = PreparationPlan(**stored_plan_dict)

    from backend.rules.models import PlanStatus
    from backend.rules.rule_engine import generate_plan_hash

    # 2. Dataset Ownership Validation
    if stored_plan.dataset_id != dataset_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cleaning plan belongs to another dataset."
        )

    # 3. Stale Revision Validation (409 Conflict)
    sub_rev = req.submitted_plan_revision
    if sub_rev is None and req.approved_plan is not None:
        sub_rev = req.approved_plan.plan_revision

    if sub_rev is not None and sub_rev < stored_plan.plan_revision:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "STALE_CLEANING_PLAN",
                "message": f"Cleaning plan execution rejected: submitted plan revision ({sub_rev}) is stale compared to current plan revision ({stored_plan.plan_revision}).",
                "current_plan_revision": stored_plan.plan_revision,
                "submitted_plan_revision": sub_rev
            }
        )

    # Submitted Approved Plan Binding Security Check
    if req.approved_plan is not None:
        if req.approved_plan.plan_id not in ("", "string") and req.approved_plan.plan_id != stored_plan.plan_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Submitted plan_id '{req.approved_plan.plan_id}' does not match stored plan id '{stored_plan.plan_id}'."
            )
        computed_app_hash = generate_plan_hash(req.approved_plan.canonical_actions, revision=req.approved_plan.plan_revision)
        if req.approved_plan.canonical_plan_hash != stored_plan.canonical_plan_hash or req.approved_plan.canonical_plan_hash != computed_app_hash:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Plan parameters or actions have been altered since plan generation."
            )

    # Internal Server-Side Plan Hash Integrity Validation
    stored_hash = generate_plan_hash(stored_plan.canonical_actions, revision=stored_plan.plan_revision)
    if stored_plan.canonical_plan_hash and stored_plan.canonical_plan_hash != stored_hash:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Plan parameters or actions have been altered since plan generation (expected '{stored_hash}', got '{stored_plan.canonical_plan_hash}')."
        )

    # 3. Source Version Lineage Validation
    try:
        lineage = get_lineage_tree(dataset_id)
        valid_version_ids = {v.version_id for v in lineage.versions}
        if stored_plan.source_version_id not in valid_version_ids:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Source dataset version changed. Regenerate the cleaning plan for the current version."
            )
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Source dataset version changed. Regenerate the cleaning plan for the current version."
        )

    # 4. Idempotency Check (Requirement 9)
    if stored_plan.status == PlanStatus.EXECUTED and req.plan_id and req.approved_plan is None:
        existing_logs = get_dataset_audit_logs(dataset_id)
        return {
            "status": "SUCCESS",
            "dataset_id": dataset_id,
            "source_version_id": stored_plan.source_version_id,
            "new_version_id": stored_plan.output_version_id or lineage.current_version_id,
            "actions_executed_count": len(existing_logs),
            "audit_logs": [entry.model_dump() if hasattr(entry, "model_dump") else entry for entry in existing_logs],
            "message": "This cleaning plan has already been executed."
        }

    # 5. Plan Status Validation (Unsaved Modifications)
    if stored_plan.status == PlanStatus.MODIFIED_UNSAVED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cleaning actions were changed after plan generation. Please click 'Save/Regenerate Plan' before executing."
        )

    # (Legacy/tampering checks using frontend payload are removed. We strictly use the canonical server plan)

    # 8. Execution of Persisted Plan
    try:
        new_version_id, audit_entries = execute_cleaning_plan(
            dataset_id=dataset_id,
            approved_plan=stored_plan,
            stored_plan=stored_plan,
            approved_action_ids=req.approved_action_ids or stored_plan.selected_action_ids
        )
    except BindingPlanMismatchError as bme:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(bme))
    except TransformationExecutionError as tee:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(tee))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Execution error: {str(e)}")

    # Mark plan as EXECUTED
    stored_plan.status = PlanStatus.EXECUTED
    stored_plan.executed_at = datetime.utcnow().isoformat()
    stored_plan.output_version_id = new_version_id
    
    plan_json = stored_plan.model_dump_json(indent=2)
    with open(METADATA_DIR / f"{dataset_id}_plan.json", "w", encoding="utf-8") as f:
        f.write(plan_json)
    with open(METADATA_DIR / f"{stored_plan.plan_id}.json", "w", encoding="utf-8") as f:
        f.write(plan_json)

    # Schedule EDA for the new clean dataset version
    background_tasks.add_task(run_background_eda, dataset_id, new_version_id)

    return {
        "status": "SUCCESS",
        "dataset_id": dataset_id,
        "source_version_id": stored_plan.source_version_id,
        "new_version_id": new_version_id,
        "actions_executed_count": len(audit_entries),
        "audit_logs": [entry.model_dump() for entry in audit_entries]
    }

@router.get("/{dataset_id}/audit-log")
async def get_audit_logs(dataset_id: str):
    return {
        "dataset_id": dataset_id,
        "audit_logs": get_dataset_audit_logs(dataset_id)
    }

@router.get("/{dataset_id}/lineage")
async def get_dataset_lineage(dataset_id: str):
    try:
        tree = get_lineage_tree(dataset_id)
        return tree.model_dump()
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
