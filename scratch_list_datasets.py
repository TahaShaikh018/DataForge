import os
import json
from pathlib import Path
from backend.config import METADATA_DIR

datasets = []
for p in METADATA_DIR.glob("*_tree.json"):
    with open(p, "r") as f:
        tree = json.load(f)
        datasets.append(tree)

if not datasets:
    print("No datasets found.")
else:
    # Sort by created_at maybe? The tree JSON usually has current_version_id or something.
    for ds in datasets:
        print(f"Dataset: {ds.get('dataset_id')} | Current Version: {ds.get('current_version_id')} | Root: {ds.get('root_version_id')}")
        versions = ds.get('versions', {})
        for k, v in versions.items():
            print(f"  Version: {k} | Rows: {v.get('rows_count')} | Kind: {v.get('version_kind')}")
