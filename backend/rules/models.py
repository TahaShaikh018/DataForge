from enum import Enum
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, computed_field, AliasChoices, model_validator
from datetime import datetime

class PlanStatus(str, Enum):
    DRAFT = "DRAFT"
    UNMODIFIED = "UNMODIFIED"
    MODIFIED_UNSAVED = "MODIFIED_UNSAVED"
    SAVED_REGENERATED = "SAVED_REGENERATED"
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"

class RiskLevel(str, Enum):
    SAFE = "SAFE"
    REVIEW = "REVIEW"
    HIGH_RISK = "HIGH_RISK"

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str) and value.upper() in ("HIGH-RISK", "HIGH_RISK"):
            return cls.HIGH_RISK
        return None

class ActionItem(BaseModel):
    action_id: str
    rule_id: str
    column: Optional[str] = None
    target_columns: List[str] = Field(default_factory=list)
    issue: str
    operation: str
    reason: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    risk: RiskLevel
    risk_level: Optional[str] = None
    requires_approval: bool
    confidence: float = 1.0
    parameters: Dict[str, Any] = Field(default_factory=dict)
    expected_effect: str
    affected_cells_count: int = 0

class PreparationPlan(BaseModel):
    plan_id: str
    dataset_id: str
    source_version_id: str
    plan_revision: int = 1
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    engine_version: str
    canonical_plan_hash: str = Field(validation_alias=AliasChoices("canonical_plan_hash", "plan_hash"))
    selected_actions_hash: Optional[str] = None
    status: PlanStatus = PlanStatus.DRAFT
    selected_action_ids: List[str] = Field(default_factory=list)
    executed_at: Optional[str] = None
    output_version_id: Optional[str] = None
    canonical_actions: List[ActionItem] = []

    @model_validator(mode="before")
    @classmethod
    def sync_actions_and_hash_from_input(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "actions" in data and isinstance(data["actions"], list):
                data["canonical_actions"] = data["actions"]
            if "plan_hash" in data:
                data["canonical_plan_hash"] = data["plan_hash"]
        return data

    @computed_field
    @property
    def actions(self) -> List[ActionItem]:
        return self.canonical_actions

    @computed_field
    @property
    def plan_hash(self) -> str:
        return self.canonical_plan_hash



