import os
import json
from pathlib import Path
from typing import Dict, Any, Optional

PREPARATIONS_BASE_DIR = Path(os.getcwd()) / "data" / "preparations"
PLANS_BASE_DIR = Path(os.getcwd()) / "data" / "plans"

def get_preparation_dir(dataset_id: str, preparation_id: str) -> Path:
    """Returns the dedicated directory path for a preparation package."""
    prep_dir = PREPARATIONS_BASE_DIR / dataset_id / preparation_id
    prep_dir.mkdir(parents=True, exist_ok=True)
    return prep_dir


def save_preparation_plan(plan_dict: Dict[str, Any]) -> Path:
    """Saves preparation plan object for user approval gate."""
    PLANS_BASE_DIR.mkdir(parents=True, exist_ok=True)
    plan_id = plan_dict["plan_id"]
    plan_file = PLANS_BASE_DIR / f"{plan_id}.json"
    with open(plan_file, "w", encoding="utf-8") as f:
        json.dump(plan_dict, f, indent=2)
    return plan_file


def load_preparation_plan(plan_id: str) -> Optional[Dict[str, Any]]:
    """Loads preparation plan object by plan_id."""
    plan_file = PLANS_BASE_DIR / f"{plan_id}.json"
    if not plan_file.exists():
        return None
    try:
        with open(plan_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get_dataset_preparations(dataset_id: str) -> Dict[str, Any]:
    """Lists all preparations created for a dataset."""
    dataset_prep_dir = PREPARATIONS_BASE_DIR / dataset_id
    if not dataset_prep_dir.exists():
        return {"dataset_id": dataset_id, "preparations": []}

    preps = []
    for prep_folder in dataset_prep_dir.iterdir():
        if prep_folder.is_dir():
            manifest_file = prep_folder / "dataset_manifest.json"
            if manifest_file.exists():
                try:
                    with open(manifest_file, "r", encoding="utf-8") as f:
                        manifest = json.load(f)
                    preps.append({
                        "preparation_id": prep_folder.name,
                        "preparation_mode": manifest.get("preparation_mode"),
                        "created_at": manifest.get("created_at"),
                        "validation_status": manifest.get("validation_status")
                    })
                except Exception:
                    pass
    return {"dataset_id": dataset_id, "preparations": preps}
