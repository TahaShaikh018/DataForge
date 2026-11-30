from typing import List
from backend.pipeline.models import PipelineStep

VALID_SEQUENCE = [
    "selection",
    "datetime",
    "imputation",
    "feature_engineering",
    "encoding",
    "scaling"
]

def validate_pipeline_step_order(steps: List[PipelineStep]) -> None:
    """Validates that pipeline steps follow the mandatory safe sequence."""
    order_map = {step_type: idx for idx, step_type in enumerate(VALID_SEQUENCE)}
    
    last_idx = -1
    for step in steps:
        if step.step_type not in order_map:
            raise ValueError(f"Unknown pipeline step type '{step.step_type}'. Must be one of {VALID_SEQUENCE}")
        curr_idx = order_map[step.step_type]
        if curr_idx < last_idx:
            raise ValueError(
                f"Invalid pipeline sequence: step '{step.step_type}' cannot appear after a step of higher sequence priority."
            )
        last_idx = curr_idx
