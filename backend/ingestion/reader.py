import uuid
import json
import csv
from io import BytesIO, StringIO
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import pandas as pd
from backend.ingestion.file_validator import FileValidationError

def detect_csv_encoding_and_delimiter(file_bytes: bytes) -> Tuple[str, str]:
    """Detects encoding and delimiter for CSV data without third-party heavy dependencies."""
    encodings_to_try = ["utf-8", "utf-8-sig", "latin1", "cp1252"]
    detected_encoding = "utf-8"
    sample_text = ""
    
    for enc in encodings_to_try:
        try:
            sample_text = file_bytes[:50000].decode(enc)
            detected_encoding = enc
            break
        except UnicodeDecodeError:
            continue
            
    if not sample_text:
        detected_encoding = "latin1"
        sample_text = file_bytes[:50000].decode("latin1", errors="replace")

    # Detect delimiter using csv.Sniffer or fallback heuristic
    delimiter = ","
    try:
        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(sample_text, delimiters=[",", ";", "\t", "|"])
        delimiter = dialect.delimiter
    except Exception:
        # Fallback heuristic: count candidate delimiters in sample lines
        lines = [line for line in sample_text.splitlines() if line.strip()][:5]
        if lines:
            counts = {d: sum(line.count(d) for line in lines) for d in [",", ";", "\t", "|"]}
            best_d = max(counts, key=counts.get)
            if counts[best_d] > 0:
                delimiter = best_d

    return detected_encoding, delimiter

def load_dataset(file_bytes: bytes, filename: str, dataset_id: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Loads CSV, XLSX, or JSON file bytes into a DataFrame along with metadata."""
    if not dataset_id:
        dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
        
    ext = Path(filename).suffix.lower()
    metadata: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "original_filename": filename,
        "format": ext.lstrip("."),
        "file_size_bytes": len(file_bytes),
        "encoding": None,
        "delimiter": None,
        "sheet_names": [],
        "duplicate_columns": [],
        "has_duplicate_columns": False,
        "original_headers": [],
    }

    df: pd.DataFrame
    try:
        if ext == ".csv":
            encoding, delimiter = detect_csv_encoding_and_delimiter(file_bytes)
            metadata["encoding"] = encoding
            metadata["delimiter"] = delimiter
            
            try:
                # Read using pandas
                buffer = StringIO(file_bytes.decode(encoding, errors="replace"))
                df = pd.read_csv(buffer, sep=delimiter, on_bad_lines="error")
            except Exception as e:
                # Attempt to parse with python engine or catch malformed rows
                buffer = StringIO(file_bytes.decode(encoding, errors="replace"))
                try:
                    df = pd.read_csv(buffer, sep=delimiter, engine="python", on_bad_lines="skip")
                    metadata["warning"] = "Some malformed rows were skipped during ingestion."
                except Exception as inner_e:
                    raise FileValidationError(f"Malformed CSV file structure: {str(e)}", code="MALFORMED_CSV")

        elif ext == ".xlsx":
            buffer = BytesIO(file_bytes)
            excel_file = pd.ExcelFile(buffer)
            metadata["sheet_names"] = excel_file.sheet_names
            if not excel_file.sheet_names:
                raise FileValidationError("Excel workbook contains no sheets.", code="EMPTY_WORKBOOK")
            df = pd.read_excel(excel_file, sheet_name=0)

        elif ext == ".json":
            encoding = "utf-8"
            metadata["encoding"] = encoding
            text = file_bytes.decode(encoding, errors="replace")
            try:
                data = json.loads(text)
            except Exception as e:
                raise FileValidationError(f"Invalid JSON file format: {str(e)}", code="INVALID_JSON")

            if isinstance(data, list):
                if not data:
                    df = pd.DataFrame()
                else:
                    df = pd.DataFrame(data)
            elif isinstance(data, dict):
                df = pd.DataFrame(data)
            else:
                raise FileValidationError("JSON content must be an array of objects or columnar dictionary.", code="UNSUPPORTED_JSON_STRUCTURE")

        else:
            raise FileValidationError(f"Unsupported format '{ext}'", code="UNSUPPORTED_FORMAT")

    except FileValidationError:
        raise
    except Exception as e:
        raise FileValidationError(f"Failed to parse file: {str(e)}", code="PARSE_ERROR")

    # Check for empty dataframe
    if df.empty and df.shape[1] == 0:
        raise FileValidationError("The uploaded file contains no tabular data or columns.", code="EMPTY_DATASET")

    # Record headers and check duplicate columns
    raw_header_names = []
    if ext == ".csv":
        try:
            encoding = metadata["encoding"] or "utf-8"
            delimiter = metadata["delimiter"] or ","
            header_line = file_bytes.decode(encoding, errors="replace").splitlines()[0]
            raw_header_names = [h.strip() for h in header_line.split(delimiter)]
        except Exception:
            raw_header_names = [str(c) for c in df.columns]
    else:
        raw_header_names = [str(c) for c in df.columns]

    metadata["original_headers"] = raw_header_names
    
    seen = set()
    duplicates = []
    for col in raw_header_names:
        if col in seen:
            duplicates.append(col)
        else:
            seen.add(col)
            
    if duplicates:
        metadata["has_duplicate_columns"] = True
        metadata["duplicate_columns"] = list(set(duplicates))
        # Ensure column names in DataFrame are uniquely named to avoid ambiguities
        df.columns = pd.Index([f"{col}_{i}" if raw_header_names.count(col) > 1 else col for i, col in enumerate(df.columns)])

    metadata["rows_count"] = int(df.shape[0])
    metadata["columns_count"] = int(df.shape[1])

    return df, metadata
