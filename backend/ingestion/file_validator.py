import os
from pathlib import Path
from backend.config import MAX_UPLOAD_SIZE_MB, ALLOWED_EXTENSIONS

class FileValidationError(Exception):
    def __init__(self, message: str, code: str = "INVALID_FILE"):
        self.message = message
        self.code = code
        super().__init__(self.message)

def validate_file_metadata(filename: str, size_bytes: int) -> str:
    """Validates filename extension and size before reading."""
    if not filename:
        raise FileValidationError("Filename cannot be empty.", code="EMPTY_FILENAME")
    
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise FileValidationError(
            f"Unsupported file format '{ext}'. Allowed formats are: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            code="UNSUPPORTED_FORMAT"
        )
    
    if size_bytes == 0:
        raise FileValidationError("Uploaded file is empty (0 bytes).", code="EMPTY_FILE")
    
    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if size_bytes > max_bytes:
        raise FileValidationError(
            f"File size ({size_bytes / (1024*1024):.2f} MB) exceeds maximum allowed limit of {MAX_UPLOAD_SIZE_MB} MB.",
            code="FILE_TOO_LARGE"
        )
    
    return ext
