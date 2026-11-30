import pytest
import io
import pandas as pd
from fastapi.testclient import TestClient
from backend.main import app

@pytest.fixture
def client():
    return TestClient(app)

@pytest.fixture
def sample_csv_normal():
    csv_content = """user_id,age,signup_date,is_active,score,category
usr_101,25,2023-01-15,True,88.5,Gold
usr_102,30,2023-02-20,False,92.0,Silver
usr_103,22,2023-03-10,True,79.0,Bronze
usr_104,45,2023-04-05,True,95.5,Gold
usr_105,35,2023-05-12,False,60.0,Silver
"""
    return csv_content.encode("utf-8")

@pytest.fixture
def sample_csv_with_missing_and_duplicates():
    csv_content = """user_id,age,signup_date,is_active,score,category
usr_101,25,2023-01-15,True,88.5,Gold
usr_101,25,2023-01-15,True,88.5,Gold
usr_102,,2023-02-20,False,,Silver
usr_103,22,,True,79.0,
usr_104,45,2023-04-05,,95.5,Gold
"""
    return csv_content.encode("utf-8")

@pytest.fixture
def sample_csv_duplicate_columns():
    csv_content = """user_id,age,age,score
usr_1,20,25,80.0
usr_2,30,35,90.0
"""
    return csv_content.encode("utf-8")

@pytest.fixture
def sample_json_data():
    json_str = """[
        {"product_id": "P001", "price": 19.99, "created_at": "2023-06-01", "in_stock": true},
        {"product_id": "P002", "price": 49.99, "created_at": "2023-06-02", "in_stock": false},
        {"product_id": "P003", "price": 9.99, "created_at": "2023-06-03", "in_stock": true}
    ]"""
    return json_str.encode("utf-8")

@pytest.fixture
def sample_xlsx_bytes():
    df = pd.DataFrame({
        "item_id": [1, 2, 3],
        "name": ["Widget A", "Widget B", "Widget C"],
        "count": [10, 20, 30]
    })
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Sheet1", index=False)
    return output.getvalue()

@pytest.fixture
def empty_file_bytes():
    return b""

@pytest.fixture
def malformed_csv_bytes():
    # Invalid csv with unmatched quotes
    return b'col1,col2\n"val1,val2\nval3,"val4'
