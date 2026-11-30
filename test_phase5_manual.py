import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def run_manual_phase5_test():
    print("=" * 60)
    print("  DATAFORGE PHASE 5 — MANUAL PREPARATION API TEST RUNNER")
    print("=" * 60)

    # 1. Health Check
    try:
        health_resp = requests.get(f"{BASE_URL}/health")
        print(f"\n1. Health Check Response: {health_resp.status_code}")
        print(f"   Payload: {health_resp.json()}")
        if health_resp.status_code != 200 or health_resp.json().get("phase") != 5:
            print("\n❌ Error: FastAPI server is not running Phase 5 backend.")
            return
    except Exception as e:
        print(f"\n❌ Connection Error: Could not connect to {BASE_URL}.")
        return

    # 2. Prepare Sample CSV
    sample_csv_content = (
        "customer_id,age,income,score,membership_tier,signup_date,churned\n"
        "C101,25,50000.0,88.5,Gold,2023-01-15,0\n"
        "C102,30,62000.0,92.0,Gold,2023-01-20,0\n"
        "C103,45,120000.0,95.5,Platinum,2023-02-10,0\n"
        "C104,22,28000.0,65.0,Silver,2023-02-28,1\n"
        "C105,24,31000.0,70.0,Silver,2023-03-05,1\n"
        "C106,55,145000.0,98.0,Platinum,2023-03-12,0\n"
        "C107,35,75000.0,85.0,Gold,2023-03-25,0\n"
        "C108,29,48000.0,60.0,Silver,2023-04-01,1\n"
        "C109,40,95000.0,91.0,Gold,2023-04-10,0\n"
        "C110,61,160000.0,99.0,Platinum,2023-04-18,0\n"
    )

    csv_filename = "manual_phase5_sample.csv"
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
    print(f"   ✅ Uploaded dataset ID: {ds_id}")

    # 4. Generate Preparation Plan (ML_TRAINING Mode)
    print(f"\n3. Requesting Preparation Plan (Mode = 'ML_TRAINING')...")
    plan_payload = {
        "source_dataset_id": ds_id,
        "preparation_mode": "ML_TRAINING",
        "target_column": "churned",
        "split_strategy": "random",
        "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
        "output_format": "csv"
    }

    plan_resp = requests.post(f"{BASE_URL}/api/datasets/{ds_id}/prepare/plan", json=plan_payload)
    if plan_resp.status_code != 200:
        print(f"❌ Plan generation failed: {plan_resp.text}")
        return

    plan_data = plan_resp.json()
    plan_id = plan_data["plan_id"]
    print(f"   ✅ Preparation Plan Generated! Plan ID: {plan_id}")

    # 5. Execute Approved Preparation Plan
    print(f"\n4. Executing Preparation Plan '{plan_id}'...")
    exec_resp = requests.post(
        f"{BASE_URL}/api/datasets/{ds_id}/prepare/execute",
        json={"plan_id": plan_id}
    )
    if exec_resp.status_code != 200:
        print(f"❌ Preparation Execution failed: {exec_resp.text}")
        return

    exec_data = exec_resp.json()
    prep_id = exec_data["preparation_id"]
    print("   ✅ Preparation Execution Complete!")
    print(f"   - Preparation ID: {prep_id}")
    print(f"   - Validation Status: {exec_data['validation_status']}")
    print(f"   - Artifact Package Dir: {exec_data['artifact_package']['preparation_dir']}")

    # 6. Retrieve Manifest & Artifact Checksums
    print(f"\n5. Fetching Manifest (/preparations/{prep_id}/manifest)...")
    man_resp = requests.get(f"{BASE_URL}/api/datasets/{ds_id}/preparations/{prep_id}/manifest")
    man_data = man_resp.json()
    print(f"   - Target Column: {man_data['target_column']}")
    print(f"   - Feature Count: {len(man_data['feature_columns'])}")
    print(f"   - Train Split Row Count: {man_data['row_counts']['train']}")
    print(f"   - Test Split Row Count: {man_data['row_counts']['test']}")

    print(f"\n6. Fetching Artifact Checksums (/preparations/{prep_id}/artifacts)...")
    art_resp = requests.get(f"{BASE_URL}/api/datasets/{ds_id}/preparations/{prep_id}/artifacts")
    checksums = art_resp.json()["checksums"]
    for artifact_name, sha in checksums.items():
        print(f"   - {artifact_name}: {sha[:16]}...")

    print("\n" + "=" * 60)
    print("  🎉 ALL PHASE 5 MANUAL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    run_manual_phase5_test()
