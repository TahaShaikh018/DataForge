import requests
import json
import time

BASE_URL = "http://127.0.0.1:8000"

def run_manual_eda_test():
    print("=" * 60)
    print("  DATAFORGE PHASE 4 — MANUAL EDA API TEST RUNNER")
    print("=" * 60)

    # 1. Check Server Health
    try:
        health_resp = requests.get(f"{BASE_URL}/health")
        print(f"\n1. Health Check Response: {health_resp.status_code}")
        print(f"   Payload: {health_resp.json()}")
        if health_resp.status_code != 200 or health_resp.json().get("phase") != 4:
            print("\n❌ Error: FastAPI server is not running Phase 4 backend. Start server with:")
            print("   uvicorn backend.main:app --reload")
            return
    except Exception as e:
        print(f"\n❌ Connection Error: Could not connect to {BASE_URL}.")
        print("   Make sure server is running: uvicorn backend.main:app --reload")
        return

    # 2. Prepare Sample Test Dataset CSV
    sample_csv_content = (
        "customer_id,age,income,score,membership_tier,signup_date,churned\n"
        "C101,25,50000.0,88.5,Gold,2023-01-15,0\n"
        "C102,30,62000.0,92.0,Gold,2023-01-20,0\n"
        "C103,45,120000.0,95.5,Platinum,2023-02-10,0\n"
        "C104,22,28000.0,65.0,Silver,2023-02-28,1\n"
        "C105,24,31000.0,70.0,Silver,2023-03-05,1\n"
        "C106,55,145000.0,98.0,Platinum,2023-03-12,0\n"
        "C107,35,75000.0,85.0,Gold,2023-03-25,0\n"
        "C108,29,,60.0,Silver,2023-04-01,1\n"
        "C109,40,95000.0,91.0,Gold,2023-04-10,0\n"
        "C110,61,160000.0,99.0,Platinum,2023-04-18,0\n"
    )

    csv_filename = "manual_eda_sample.csv"
    with open(csv_filename, "w", encoding="utf-8") as f:
        f.write(sample_csv_content)

    # 3. Upload Dataset
    print("\n2. Uploading sample dataset...")
    with open(csv_filename, "rb") as f:
        upload_resp = requests.post(f"{BASE_URL}/api/upload", files={"file": (csv_filename, f, "text/csv")})
    
    if upload_resp.status_code != 200:
        print(f"❌ Upload failed: {upload_resp.text}")
        return

    ds_id = upload_resp.json()["dataset_metadata"]["dataset_id"]
    print(f"   ✅ Dataset uploaded successfully! Dataset ID: {ds_id}")

    # 4. Trigger EDA Analysis
    print(f"\n3. Triggering EDA Analysis on dataset '{ds_id}' (Target = 'churned')...")
    analyze_resp = requests.post(
        f"{BASE_URL}/api/datasets/{ds_id}/eda/analyze",
        json={"target_column": "churned"}
    )
    if analyze_resp.status_code != 200:
        print(f"❌ EDA Analysis failed: {analyze_resp.text}")
        return

    eda_report = analyze_resp.json()
    print("   ✅ EDA Analysis execution complete!")
    print(f"   - Analysis ID: {eda_report['metadata']['analysis_id']}")
    print(f"   - Rows Scanned: {eda_report['overview']['row_count']}")
    print(f"   - Columns Scanned: {eda_report['overview']['column_count']}")
    print(f"   - Execution Time: {eda_report['metadata']['execution_duration_seconds']}s")

    # 5. Retrieve Findings Endpoint
    print(f"\n4. Fetching Findings Endpoint (/eda/findings)...")
    findings_resp = requests.get(f"{BASE_URL}/api/datasets/{ds_id}/eda/findings")
    findings_data = findings_resp.json()
    print(f"   Total Findings Generated: {findings_data['total_findings']}")
    for idx, f in enumerate(findings_data['findings'][:3], 1):
        print(f"   [{idx}] {f['severity']} - {f['title']}: {f['description']}")

    # 6. Retrieve Summary Endpoint
    print(f"\n5. Fetching EDA Summary Endpoint (/eda/summary)...")
    summary_resp = requests.get(f"{BASE_URL}/api/datasets/{ds_id}/eda/summary")
    summary_data = summary_resp.json()
    print(f"   - Overall Missing %: {summary_data['overall_missing_pct']}%")
    print(f"   - High Severity Findings: {summary_data['critical_and_high_severity_findings_count']}")

    # 7. Retrieve Visualizations Payload
    print(f"\n6. Fetching Visualizations Payload (/eda/visualizations)...")
    vis_resp = requests.get(f"{BASE_URL}/api/datasets/{ds_id}/eda/visualizations")
    vis_data = vis_resp.json()["visualizations"]
    print(f"   - Histograms generated: {len(vis_data['histograms'])}")
    print(f"   - Boxplots generated: {len(vis_data['boxplots'])}")
    print(f"   - Bar charts generated: {len(vis_data['bar_charts'])}")
    print(f"   - Correlation heatmap available: {'Yes' if vis_data['correlation_heatmap'] else 'No'}")

    print("\n" + "=" * 60)
    print("  🎉 ALL PHASE 4 MANUAL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    run_manual_eda_test()
