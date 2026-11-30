import pytest
from backend.ingestion.file_validator import validate_file_metadata, FileValidationError

def test_validate_valid_extensions():
    assert validate_file_metadata("test.csv", 100) == ".csv"
    assert validate_file_metadata("data.XLSX", 500) == ".xlsx"
    assert validate_file_metadata("input.json", 200) == ".json"

def test_validate_empty_filename():
    with pytest.raises(FileValidationError) as exc:
        validate_file_metadata("", 100)
    assert exc.value.code == "EMPTY_FILENAME"

def test_validate_unsupported_format():
    with pytest.raises(FileValidationError) as exc:
        validate_file_metadata("archive.zip", 100)
    assert exc.value.code == "UNSUPPORTED_FORMAT"

def test_validate_empty_file():
    with pytest.raises(FileValidationError) as exc:
        validate_file_metadata("test.csv", 0)
    assert exc.value.code == "EMPTY_FILE"

def test_validate_oversized_file():
    with pytest.raises(FileValidationError) as exc:
        # 101 MB exceeds default limit 100 MB
        validate_file_metadata("large.csv", 101 * 1024 * 1024)
    assert exc.value.code == "FILE_TOO_LARGE"
