from typing import Dict, Any, List

class FeatureLineageTracker:
    """Tracks dependency graph and transformations for every generated or transformed feature."""
    def __init__(self):
        self.lineage: Dict[str, Dict[str, Any]] = {}

    def record_passthrough(self, col: str):
        if col not in self.lineage:
            self.lineage[col] = {
                "source": [col],
                "transformation": "identity",
                "derived": False
            }

    def record_transformation(self, output_col: str, source_cols: List[str], transformation_name: str, params: Dict[str, Any]):
        self.lineage[output_col] = {
            "source": source_cols,
            "transformation": transformation_name,
            "parameters": params,
            "derived": True
        }

    def get_lineage(self) -> Dict[str, Dict[str, Any]]:
        return self.lineage
