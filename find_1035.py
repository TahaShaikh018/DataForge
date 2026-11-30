import json
from backend.config import METADATA_DIR

for p in METADATA_DIR.glob("ds_*.json"):
    if "_audit_log" in p.name or "_lineage" in p.name or "_plan" in p.name or "_pipeline" in p.name:
        continue
    
    with open(p, "r") as f:
        meta = json.load(f)
        
    ds_id = meta.get("dataset_id")
    versions = meta.get("versions", {})
    for v_id, v_data in versions.items():
        print(f"Dataset {ds_id}, Version {v_id} rows: {v_data.get('rows_count')}")
