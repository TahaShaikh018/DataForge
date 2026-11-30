import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from backend.config import METADATA_DIR

class AuditLogEntry(BaseModel):
    audit_id: str
    event_id: Optional[str] = None
    operation: str
    plan_id: Optional[str] = None
    plan_revision: Optional[int] = None
    source_version_id: str
    output_version_id: str
    executed_action_ids: List[str] = Field(default_factory=list)
    canonical_plan_hash: Optional[str] = None
    affected_cells: int = 0
    removed_rows: int = 0
    risk_tier: str = "SAFE"
    execution_timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    timestamp: Optional[str] = None
    
    # legacy fields for compatibility
    action_id: Optional[str] = None
    input_version_id: Optional[str] = None
    affected_columns: List[str] = Field(default_factory=list)
    target_columns: List[str] = Field(default_factory=list)
    affected_rows_count: Optional[int] = None
    affected_cells_count: Optional[int] = None
    before_metrics: Dict[str, Any] = Field(default_factory=dict)
    after_metrics: Dict[str, Any] = Field(default_factory=dict)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    rule_id: Optional[str] = None
    risk_level: Optional[str] = None
    approval_status: Optional[str] = None
    validation_result: Optional[str] = None
    status: Optional[str] = None

def get_audit_log_path(dataset_id: str) -> Path:
    return METADATA_DIR / f"{dataset_id}_audit_log.json"

def get_dataset_audit_logs(dataset_id: str) -> List[Dict[str, Any]]:
    path = get_audit_log_path(dataset_id)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def append_audit_logs(dataset_id: str, entries: List[AuditLogEntry]) -> None:
    path = get_audit_log_path(dataset_id)
    current_logs = get_dataset_audit_logs(dataset_id)
    
    new_dicts = [e.model_dump() for e in entries]
    current_logs.extend(new_dicts)
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(current_logs, f, indent=2)
