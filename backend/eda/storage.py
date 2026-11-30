import os
import json
from typing import Dict, Any, Optional

STORAGE_BASE_DIR = os.path.join(os.getcwd(), "data", "eda")

def get_eda_dir(dataset_id: str) -> str:
    """Returns the base directory for storing EDA artifacts for a dataset."""
    eda_dir = os.path.join(STORAGE_BASE_DIR, dataset_id)
    os.makedirs(eda_dir, exist_ok=True)
    return eda_dir


def save_eda_report(dataset_id: str, report: Dict[str, Any]) -> str:
    """
    Saves the full EDA report object and isolated visualizations payload to JSON files.
    Returns the file path of the main report artifact.
    """
    eda_dir = get_eda_dir(dataset_id)
    report_path = os.path.join(eda_dir, "eda_report.json")
    vis_path = os.path.join(eda_dir, "visualizations.json")

    # Extract visualizations payload if present
    visualizations = report.get("visualizations", {})

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(vis_path, "w", encoding="utf-8") as f:
        json.dump(visualizations, f, indent=2)

    return report_path


def load_eda_report(dataset_id: str) -> Optional[Dict[str, Any]]:
    """Loads the full EDA report for a dataset if it exists."""
    report_path = os.path.join(get_eda_dir(dataset_id), "eda_report.json")
    if not os.path.exists(report_path):
        return None
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_visualizations(dataset_id: str) -> Optional[Dict[str, Any]]:
    """Loads the visual chart payload for a dataset if it exists."""
    vis_path = os.path.join(get_eda_dir(dataset_id), "visualizations.json")
    if not os.path.exists(vis_path):
        return None
    try:
        with open(vis_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
