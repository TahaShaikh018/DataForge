import os
import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path("C:/Users/mdtah/OneDrive/Desktop/Desktop Archive/DataForge")
METADATA_DIR = BASE_DIR / "storage" / "metadata"
PREP_DIR = BASE_DIR / "data" / "preparations"
PLANS_DIR = BASE_DIR / "data" / "plans"

ds_id = "ds_1087bbaae8f2"
prep_id = "prep_ca2510d987f5"
plan_id = "plan_114098cedd34" 

manifest_path = PREP_DIR / ds_id / prep_id / "dataset_manifest.json"
pipeline_path = PREP_DIR / ds_id / prep_id / "pipeline.json"

if manifest_path.exists():
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
        print(f"1. ML prep source_version_id is v2: {manifest.get('source_version_id') == 'v2'} (value: {manifest.get('source_version_id')})")
        print(f"2. Source row count is exactly 1035: {manifest.get('source_row_count') == 1035} (value: {manifest.get('source_row_count')})")
        
        # 3. Train + validation + test rows equal exactly 1035.
        artifacts = manifest.get('artifacts', {})
        total_rows = 0
        for name, path in artifacts.items():
            if name in ["prepared_train", "prepared_val", "prepared_test"] and path:
                try:
                    split_df = pd.read_csv(path)
                    total_rows += len(split_df)
                    print(f"  - {name} rows: {len(split_df)}")
                except Exception as e:
                    print(f"  - Could not load split {name}: {e}")
        print(f"3. Train + val + test rows equal exactly 1035: {total_rows == 1035} (value: {total_rows})")
        
        print(f"5. Source columns count: {len(manifest.get('source_feature_columns', []))} (expected to be preserved correctly)")
        print(f"6. Manifest prep ID references the same preparation_id: {manifest.get('preparation_id') == prep_id}")
else:
    print(f"Manifest not found at {manifest_path}")

if pipeline_path.exists():
    with open(pipeline_path, "r") as f:
        pipe = json.load(f)
        print(f"6. Pipeline metadata references the same preparation_id: {pipe.get('preparation_id') == prep_id} (value: {pipe.get('preparation_id')})")
    
# 7. Final Preparation does not overwrite dataset current_version_id.
lineage_path = METADATA_DIR / f"{ds_id}_lineage.json"
with open(lineage_path, "r") as f:
    lineage = json.load(f)
    print(f"7. Final Preparation does not overwrite dataset current_version_id (should be v2): {lineage.get('current_version_id') == 'v2'} (value: {lineage.get('current_version_id')})")
    versions = lineage.get("versions", [])
    v3_v4_exists = any(v.get("version_id") in ["v3", "v4"] for v in versions)
    print(f"4. ML preparation creates only a preparation artifact, never v3/v4 dataset versions (v3/v4 exists?): {v3_v4_exists}")
    
# 8. EDA remains attached to complete dataset version v2
eda_path = METADATA_DIR / f"{ds_id}.json"
with open(eda_path, "r") as f:
    eda = json.load(f)
    eda_version = eda.get('metadata', {}).get('version_id') or eda.get('dataset_metadata', {}).get('version_id')
    print(f"8. EDA report remains attached to complete dataset version v2: {eda_version == 'v2'} (value: {eda_version})")

