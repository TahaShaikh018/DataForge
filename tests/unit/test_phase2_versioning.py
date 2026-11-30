import os
import pandas as pd
from backend.versioning.manager import init_version_tree, get_lineage_tree, add_dataset_version, load_version_dataframe

def test_version_lineage_creation(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    raw_path = str(tmp_path / "raw.csv")
    df.to_csv(raw_path, index=False)
    
    with open(raw_path, "rb") as f:
        content = f.read()
        
    tree = init_version_tree("ds_test_v", raw_path, content, 3, 2)
    assert tree.dataset_id == "ds_test_v"
    assert tree.current_version_id == "v1"
    assert len(tree.versions) == 1
    
    # Add cleaned version
    df_clean = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    v2 = add_dataset_version("ds_test_v", df_clean, "v1", {"applied": "test"})
    assert v2.version_id == "v2"
    assert v2.parent_version_id == "v1"
    
    tree_updated = get_lineage_tree("ds_test_v")
    assert tree_updated.current_version_id == "v2"
    assert len(tree_updated.versions) == 2
    
    # Load version dataframes
    df_v1, ver_v1 = load_version_dataframe("ds_test_v", "v1")
    assert ver_v1.version_id == "v1"
    assert df_v1.shape == (3, 2)
    
    df_v2, ver_v2 = load_version_dataframe("ds_test_v", "v2")
    assert ver_v2.version_id == "v2"
    assert df_v2.shape == (3, 2)
