import os
from pathlib import Path

ENGINE_VERSION = "0.1.0-phase1"
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage" / "raw_datasets"
METADATA_DIR = BASE_DIR / "storage" / "metadata"

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE_MB = 100
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".json"}
LARGE_DATASET_ROW_THRESHOLD = 100000
