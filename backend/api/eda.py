from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel

from backend.versioning.manager import load_version_dataframe
from backend.eda.report import run_full_eda
from backend.eda.storage import save_eda_report, load_eda_report, load_visualizations

router = APIRouter(prefix="/api/datasets", tags=["eda"])


class AnalyzeRequest(BaseModel):
    target_column: Optional[str] = None
    version_id: Optional[str] = None


@router.post("/{dataset_id}/eda/analyze")
async def analyze_dataset_eda(dataset_id: str, req: AnalyzeRequest = AnalyzeRequest()):
    """
    Triggers complete, deterministic Exploratory Data Analysis (EDA) on the dataset.
    Does not mutate the source dataset. Persists EDA report and visualizations to storage.
    """
    try:
        df, ver = load_version_dataframe(dataset_id, req.version_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load dataset for EDA: {str(e)}"
        )

    try:
        report = run_full_eda(
            df=df,
            dataset_id=dataset_id,
            target_column=req.target_column,
            dataset_version=ver.version_id
        )
        save_eda_report(dataset_id, report)
        return report
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"EDA execution failed: {str(e)}"
        )


@router.get("/{dataset_id}/eda/report")
async def get_eda_report(dataset_id: str):
    """
    Retrieves the complete cached EDA report for a dataset.
    """
    report = load_eda_report(dataset_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No EDA report found for dataset '{dataset_id}'. Run EDA analysis first."
        )
    
    # Sanitize cached report version to match latest valid complete dataset version
    from backend.versioning.manager import resolve_complete_dataset_version
    try:
        valid_ver = resolve_complete_dataset_version(dataset_id)
        if report.get("metadata", {}).get("dataset_version") != valid_ver.version_id:
            report["metadata"]["dataset_version"] = valid_ver.version_id
    except Exception:
        pass

    return report


@router.get("/{dataset_id}/eda/findings")
async def get_eda_findings(
    dataset_id: str,
    severity: Optional[str] = Query(None, description="Filter findings by severity: CRITICAL, HIGH, MEDIUM, LOW, INFO")
):
    """
    Retrieves evidence-validated EDA findings, optionally filtered by severity.
    """
    report = load_eda_report(dataset_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No EDA report found for dataset '{dataset_id}'."
        )

    findings = report.get("findings", [])
    if severity:
        sev_upper = severity.upper()
        findings = [f for f in findings if f.get("severity") == sev_upper]

    return {
        "dataset_id": dataset_id,
        "total_findings": len(findings),
        "severity_filter": severity,
        "findings": findings
    }


@router.get("/{dataset_id}/eda/correlations")
async def get_eda_correlations(dataset_id: str):
    """
    Retrieves Pearson and Spearman correlation matrices with FDR p-value metadata.
    """
    report = load_eda_report(dataset_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No EDA report found for dataset '{dataset_id}'."
        )

    return {
        "dataset_id": dataset_id,
        "correlations": report.get("correlations", {})
    }


@router.get("/{dataset_id}/eda/visualizations")
async def get_eda_visualizations(dataset_id: str):
    """
    Retrieves pre-binned JSON chart payloads for frontend visualization rendering.
    """
    visualizations = load_visualizations(dataset_id)
    if not visualizations:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No visualization payloads found for dataset '{dataset_id}'."
        )

    return {
        "dataset_id": dataset_id,
        "visualizations": visualizations
    }


@router.get("/{dataset_id}/eda/summary")
async def get_eda_summary(dataset_id: str):
    """
    Retrieves a high-level summary of the EDA findings and dataset overview.
    """
    report = load_eda_report(dataset_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No EDA report found for dataset '{dataset_id}'."
        )

    overview = report.get("overview", {})
    findings = report.get("findings", [])
    missingness = report.get("missingness", {})

    high_severity_findings = [f for f in findings if f.get("severity") in ["CRITICAL", "HIGH"]]

    return {
        "dataset_id": dataset_id,
        "analysis_id": report.get("metadata", {}).get("analysis_id"),
        "generated_at": report.get("metadata", {}).get("generated_at"),
        "total_rows": overview.get("row_count", 0),
        "total_columns": overview.get("column_count", 0),
        "overall_missing_pct": missingness.get("overall_missing_pct", 0.0),
        "total_findings": len(findings),
        "critical_and_high_severity_findings_count": len(high_severity_findings),
        "top_findings": high_severity_findings[:5]
    }
