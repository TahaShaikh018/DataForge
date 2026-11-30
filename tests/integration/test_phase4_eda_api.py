import pytest
import pandas as pd
from pathlib import Path

def test_full_phase4_eda_api_workflow(client, sample_csv_with_missing_and_duplicates):
    # 1. Verify health check reports Phase 4
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["phase"] >= 4


    # 2. Upload dataset
    upload_res = client.post(
        "/api/upload",
        files={"file": ("eda_sample.csv", sample_csv_with_missing_and_duplicates, "text/csv")}
    )
    assert upload_res.status_code == 200
    ds_id = upload_res.json()["dataset_metadata"]["dataset_id"]

    # 3. Trigger EDA Analysis
    analyze_res = client.post(
        f"/api/datasets/{ds_id}/eda/analyze",
        json={"target_column": "age"}
    )
    assert analyze_res.status_code == 200
    report = analyze_res.json()
    assert report["metadata"]["dataset_id"] == ds_id
    assert report["target_analysis"]["target_column"] == "age"
    assert "findings" in report
    assert "visualizations" in report

    # 4. Fetch Full EDA Report
    report_res = client.get(f"/api/datasets/{ds_id}/eda/report")
    assert report_res.status_code == 200
    report_fetched = report_res.json()
    assert report_fetched["metadata"]["analysis_id"] == report["metadata"]["analysis_id"]

    # 5. Fetch EDA Findings
    findings_res = client.get(f"/api/datasets/{ds_id}/eda/findings")
    assert findings_res.status_code == 200
    findings_data = findings_res.json()
    assert "findings" in findings_data
    assert findings_data["total_findings"] == len(report["findings"])

    # 6. Fetch EDA Correlations
    corr_res = client.get(f"/api/datasets/{ds_id}/eda/correlations")
    assert corr_res.status_code == 200
    corr_data = corr_res.json()
    assert "correlations" in corr_data

    # 7. Fetch EDA Visualizations Payload
    vis_res = client.get(f"/api/datasets/{ds_id}/eda/visualizations")
    assert vis_res.status_code == 200
    vis_data = vis_res.json()
    assert "visualizations" in vis_data
    assert "histograms" in vis_data["visualizations"]

    # 8. Fetch EDA Summary
    sum_res = client.get(f"/api/datasets/{ds_id}/eda/summary")
    assert sum_res.status_code == 200
    sum_data = sum_res.json()
    assert sum_data["dataset_id"] == ds_id
    assert "critical_and_high_severity_findings_count" in sum_data
