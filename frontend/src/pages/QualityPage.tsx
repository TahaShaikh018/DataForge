import React, { useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDataset } from '../context/DatasetContext';
import { StatusBadge } from '../components/common/StatusBadge';
import { PageHeader } from '../components/common/PageHeader';
import { StatMetric } from '../components/common/StatMetric';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { NoDatasetSelected } from '../components/common/NoDatasetSelected';
import { ShieldAlert, AlertTriangle, CheckCircle2, Layers, ArrowRight, RefreshCw } from 'lucide-react';
import { getProfileColumns, getColumnRole } from '../utils/schemaUtils';

export const QualityPage: React.FC = () => {
  const navigate = useNavigate();
  const { datasetId, profile, isLoading: contextLoading, error: contextError, refreshDataset } = useDataset();

  useEffect(() => {
    if (datasetId && !profile) {
      refreshDataset();
    }
  }, [datasetId, profile]);

  if (!datasetId) {
    return <NoDatasetSelected pageTitle="Data Quality Control Center" />;
  }

  if (contextLoading && !profile) {
    return <LoadingSpinner message="Loading dataset quality audit..." />;
  }

  if (contextError || !profile) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <PageHeader
          title="Data Quality Control Center"
          description={`Quality audit for dataset ${datasetId}`}
        />
        <ErrorMessage
          title="Quality Audit Error"
          message={contextError || 'Dataset profile quality metrics could not be loaded.'}
          onRetry={refreshDataset}
        />
      </div>
    );
  }

  const datasetSummary = profile.dataset_summary || {};
  const totalRows = datasetSummary.total_rows || (profile as any)?.dataset_metadata?.row_count || 0;
  const dupRows = datasetSummary.duplicate_rows_count || 0;
  const dupIndices = datasetSummary.exact_duplicate_row_indices || [];
  const dupPct = totalRows > 0 ? ((dupRows / totalRows) * 100).toFixed(2) : '0.00';

  const overallMissingPct = profile.missingness_summary?.overall_missing_pct ?? datasetSummary.missing_cells_percentage ?? 0;

  // Extract all columns robustly across schema_intelligence, statistical_profiles, and column_profiles
  const colNames = getProfileColumns(profile);
  const allColumnsList = colNames.map((colName) => {
    const prof = profile.column_profiles?.[colName] || profile.statistical_profiles?.[colName] || {};
    const stats = prof.statistics || prof || {};
    const mCnt = stats.null_count !== undefined ? stats.null_count : (stats.missing_count || 0);
    const mRate = stats.null_percentage !== undefined ? stats.null_percentage / 100 : (stats.missing_rate || 0);
    const mPct = mRate * 100;
    const dtype = getColumnRole(profile, colName);
    const uniqueCnt = stats.unique_count !== undefined ? stats.unique_count : 'N/A';

    let severity: 'HIGH_RISK' | 'REVIEW' | 'SAFE' = 'SAFE';
    let recAction = 'None (Clean)';

    if (mPct > 40) {
      severity = 'HIGH_RISK';
      recAction = 'Feature Exclusion (High Missingness)';
    } else if (mPct > 0) {
      severity = 'REVIEW';
      recAction = 'Deterministic Imputation';
    } else if (typeof uniqueCnt === 'number' && uniqueCnt === 1 && totalRows > 1) {
      severity = 'REVIEW';
      recAction = 'Constant Column Removal';
    }

    return {
      column: colName,
      dtype,
      missing_count: mCnt,
      missing_pct: mPct,
      unique_count: uniqueCnt,
      severity,
      recAction
    };
  });

  const colsWithMissing = allColumnsList.filter((c) => c.missing_pct > 0);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <PageHeader
        title="Data Quality Control Center"
        description={`Deterministic quality evidence audit for dataset ${datasetId}`}
        actions={
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <button className="btn btn-secondary" onClick={() => refreshDataset()} title="Re-fetch quality profile">
              <RefreshCw size={13} /> Refresh Audit
            </button>
            <button className="btn btn-primary" onClick={() => navigate('/cleaning')}>
              Go to Cleaning Review <ArrowRight size={14} />
            </button>
          </div>
        }
      />

      <div className="grid-cols-3">
        <StatMetric
          label="Overall Missingness"
          value={`${(overallMissingPct || 0).toFixed(2)}%`}
          sub={`${colsWithMissing.length} of ${allColumnsList.length} columns contain missing values`}
          icon={<AlertTriangle size={18} style={{ color: (overallMissingPct || 0) > 10 ? 'var(--status-review)' : 'var(--status-safe)' }} />}
        />
        <StatMetric
          label="Exact Duplicate Rows"
          value={dupRows}
          sub={dupRows > 0 ? `${dupPct}% of dataset (${totalRows} total rows)` : 'Zero duplicate rows'}
          icon={<Layers size={18} style={{ color: dupRows > 0 ? 'var(--status-risk)' : 'var(--status-safe)' }} />}
        />
        <StatMetric
          label="Quality Risk Assessment"
          value={
            dupRows > 0 || (overallMissingPct || 0) > 20 ? (
              <StatusBadge status="REVIEW" label="Review Recommended" />
            ) : (
              <StatusBadge status="SAFE" label="Clean & Valid" />
            )
          }
          sub="Based on Phase 2 quality rules"
          icon={<ShieldAlert size={18} style={{ color: 'var(--accent-secondary)' }} />}
        />
      </div>

      {/* Duplicate Rows Warning & Audit Section */}
      {dupRows > 0 && (
        <WorkstationPanel
          title={
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', width: '100%' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--status-risk)' }}>
                <Layers size={16} />
                <span style={{ fontWeight: 700 }}>Exact Duplicate Rows Detected ({dupRows} Rows)</span>
              </div>
              <button
                className="btn btn-secondary font-mono"
                style={{ height: '26px', fontSize: '11px' }}
                onClick={() => navigate('/cleaning')}
              >
                Go to Cleaning Review <ArrowRight size={12} />
              </button>
            </div>
          }
        >
          <div style={{ padding: '4px 0' }}>
            <div style={{ fontSize: '12px', color: 'var(--text-main)', marginBottom: '8px', lineHeight: 1.5 }}>
              The dataset contains <strong>{dupRows} exact duplicate rows</strong> ({dupPct}% of all {totalRows} records). Duplicate rows introduce measurement bias, distort statistical estimators, and cause synthetic data leakage.
            </div>

            {dupIndices.length > 0 && (
              <div style={{ background: 'var(--bg-app)', border: '1px solid var(--border-color)', padding: '10px 12px', borderRadius: 'var(--radius-sm)', marginBottom: '10px' }}>
                <span className="font-mono" style={{ fontSize: '11px', color: 'var(--text-dim)', display: 'block', marginBottom: '4px' }}>
                  Duplicate Row Index Sample:
                </span>
                <div className="font-mono" style={{ fontSize: '11px', color: 'var(--status-risk)' }}>
                  [{dupIndices.slice(0, 15).join(', ')}{dupIndices.length > 15 ? `, ... (+${dupIndices.length - 15} more)` : ''}]
                </div>
              </div>
            )}

            <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              <strong>Recommended Remediation:</strong> Navigate to the <strong>Cleaning Review</strong> section to approve the deterministic deduplication rule prior to ML modeling.
            </div>
          </div>
        </WorkstationPanel>
      )}

      {/* Comprehensive Column Quality Audit Table */}
      <WorkstationPanel
        title={
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', width: '100%' }}>
            <span>
              <CheckCircle2 size={15} style={{ verticalAlign: 'middle', marginRight: '6px' }} />
              Column Quality Audit Table ({allColumnsList.length} Columns)
            </span>
            <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 'normal' }}>
              {colsWithMissing.length} column(s) with missing values
            </span>
          </div>
        }
      >
        {allColumnsList.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', padding: '16px', fontSize: '12px' }}>
            No column profile metadata available.
          </p>
        ) : (
          <div className="table-container">
            <table className="workstation-table">
              <thead>
                <tr>
                  <th>Column Name</th>
                  <th>Data Type</th>
                  <th>Missing Count</th>
                  <th>Missing %</th>
                  <th>Unique Values</th>
                  <th>Severity Risk</th>
                  <th>Recommended Action</th>
                </tr>
              </thead>
              <tbody>
                {allColumnsList.map((item) => (
                  <tr key={item.column}>
                    <td className="font-mono" style={{ fontWeight: 600, color: 'var(--text-main)' }}>
                      {item.column}
                    </td>
                    <td className="font-mono" style={{ fontSize: '11px', color: 'var(--text-dim)' }}>
                      {item.dtype}
                    </td>
                    <td>{item.missing_count}</td>
                    <td style={{ fontWeight: item.missing_pct > 0 ? 600 : 'normal', color: item.missing_pct > 0 ? 'var(--status-review)' : 'inherit' }}>
                      {item.missing_pct.toFixed(2)}%
                    </td>
                    <td className="font-mono">{item.unique_count}</td>
                    <td>
                      <StatusBadge status={item.severity} />
                    </td>
                    <td style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      {item.recAction}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </WorkstationPanel>
    </div>
  );
};
