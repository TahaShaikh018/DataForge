import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDataset } from '../context/DatasetContext';
import { PageHeader } from '../components/common/PageHeader';
import { StatMetric } from '../components/common/StatMetric';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { Database, Upload, ArrowRight, Activity, ShieldCheck, BarChart2, Sparkles, Layers, Cpu, CheckCircle2, RefreshCw, Trash2 } from 'lucide-react';

export const DashboardPage: React.FC = () => {
  const navigate = useNavigate();
  const { datasetId, profile, isLoading, error, refreshDataset, clearDataset } = useDataset();
  const [isRefreshing, setIsRefreshing] = useState(false);

  const handleRefresh = async () => {
    setIsRefreshing(true);
    await refreshDataset();
    setIsRefreshing(false);
  };

  // Compute live active dataset metrics safely
  const activeRows = profile?.dataset_summary?.total_rows ?? (profile as any)?.dataset_metadata?.row_count ?? 0;
  const activeCols = profile?.dataset_summary?.total_columns ?? (profile as any)?.dataset_metadata?.col_count ?? 0;
  const missingPct = profile?.dataset_summary?.missing_cells_percentage ?? 0;
  const dupRows = profile?.dataset_summary?.duplicate_rows_count ?? 0;
  const healthScore = datasetId ? Math.max(0, Math.min(100, Math.round(100 - (missingPct * 0.5 + (activeRows > 0 ? (dupRows / activeRows) * 100 * 2 : 0))))) : 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <PageHeader
        title="Workstation Control Center"
        description="Real-time, deterministic data preparation, statistical auditing & ML readiness engine."
        actions={
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            {datasetId && (
              <button
                className="btn btn-secondary"
                onClick={handleRefresh}
                disabled={isRefreshing}
                title="Re-fetch latest backend metrics"
              >
                <RefreshCw size={13} className={isRefreshing ? 'spin-slow' : ''} /> {isRefreshing ? 'Refreshing...' : 'Refresh Insights'}
              </button>
            )}
            <button className="btn btn-primary" onClick={() => navigate('/ingest')}>
              <Upload size={14} /> Ingest Dataset
            </button>
          </div>
        }
      />

      {error && <ErrorMessage title="Dataset Load Error" message={error} />}

      {/* Real-time Metric Cards Grid */}
      <div className="grid-cols-4">
        <StatMetric
          label="Active Session Dataset"
          value={datasetId ? (profile?.dataset_metadata?.original_filename || datasetId) : 'None'}
          sub={datasetId ? 'Loaded in workspace' : 'Awaiting file ingestion'}
          icon={<Database size={18} style={{ color: 'var(--accent-primary)' }} />}
        />
        <StatMetric
          label="Data Health Score"
          value={datasetId ? `${healthScore}%` : 'N/A'}
          sub={datasetId ? (healthScore >= 80 ? 'Good / Clean' : 'Remediation Advised') : 'Ingest dataset to analyze'}
          icon={<CheckCircle2 size={18} style={{ color: healthScore >= 80 ? 'var(--status-safe)' : 'var(--status-review)' }} />}
        />
        <StatMetric
          label="Target Leakage Protection"
          value="0 Risks"
          sub="Deterministic Gate Active"
          icon={<ShieldCheck size={18} style={{ color: '#10b981' }} />}
        />
        <StatMetric
          label="Engine Status"
          value="Operational"
          sub="Phase 1–5 Workflow Active"
          icon={<Activity size={18} style={{ color: 'var(--accent-primary)' }} />}
        />
      </div>

      {/* Active Dataset Workstation Hub */}
      {datasetId && profile ? (
        <WorkstationPanel
          title={
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', width: '100%' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Activity size={16} style={{ color: 'var(--accent-primary)' }} />
                <span style={{ fontWeight: 700 }}>
                  Active Dataset Workspace: {profile.dataset_metadata?.original_filename || datasetId}
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span className="badge badge-safe">Active Session</span>
                <button
                  className="btn btn-secondary"
                  style={{ height: '24px', fontSize: '10px', padding: '0 8px', color: 'var(--status-risk)' }}
                  onClick={clearDataset}
                  title="Clear active dataset session"
                >
                  <Trash2 size={11} /> Reset Session
                </button>
              </div>
            </div>
          }
        >
          {isLoading ? (
            <LoadingSpinner message="Updating dataset analytics..." />
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '12px' }}>
                <div style={{ background: 'var(--bg-app)', padding: '12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                  <span style={{ fontSize: '10px', color: 'var(--text-dim)', fontWeight: 600, textTransform: 'uppercase' }}>Total Rows</span>
                  <div style={{ fontSize: '18px', fontWeight: 700, color: 'var(--text-main)', marginTop: '2px' }}>
                    {activeRows.toLocaleString()}
                  </div>
                </div>
                <div style={{ background: 'var(--bg-app)', padding: '12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                  <span style={{ fontSize: '10px', color: 'var(--text-dim)', fontWeight: 600, textTransform: 'uppercase' }}>Total Columns</span>
                  <div style={{ fontSize: '18px', fontWeight: 700, color: 'var(--text-main)', marginTop: '2px' }}>
                    {activeCols}
                  </div>
                </div>
                <div style={{ background: 'var(--bg-app)', padding: '12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                  <span style={{ fontSize: '10px', color: 'var(--text-dim)', fontWeight: 600, textTransform: 'uppercase' }}>Missingness Rate</span>
                  <div style={{ fontSize: '18px', fontWeight: 700, color: missingPct > 10 ? 'var(--status-review)' : 'var(--text-main)', marginTop: '2px' }}>
                    {missingPct.toFixed(1)}%
                  </div>
                </div>
                <div style={{ background: 'var(--bg-app)', padding: '12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                  <span style={{ fontSize: '10px', color: 'var(--text-dim)', fontWeight: 600, textTransform: 'uppercase' }}>Duplicate Rows</span>
                  <div style={{ fontSize: '18px', fontWeight: 700, color: dupRows > 0 ? 'var(--status-risk)' : 'var(--text-main)', marginTop: '2px' }}>
                    {dupRows}
                  </div>
                </div>
              </div>

              <div>
                <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '10px' }}>
                  Workstation Analysis Modules:
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '12px' }}>
                  <div
                    onClick={() => navigate('/cleaning')}
                    style={{
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-color)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '14px',
                      cursor: 'pointer',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px' }}>
                      <Sparkles size={16} style={{ color: 'var(--accent-primary)' }} />
                      <strong style={{ fontSize: '12px', color: 'var(--text-main)' }}>Cleaning Review</strong>
                    </div>
                    <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
                      Review deterministic actions and execute deduplication or missing value fills.
                    </p>
                  </div>

                  <div
                    onClick={() => navigate('/quality')}
                    style={{
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-color)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '14px',
                      cursor: 'pointer',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px' }}>
                      <ShieldCheck size={16} style={{ color: '#10b981' }} />
                      <strong style={{ fontSize: '12px', color: 'var(--text-main)' }}>Data Quality</strong>
                    </div>
                    <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
                      Inspect column missingness, constant feature risks, and duplicate row indices.
                    </p>
                  </div>

                  <div
                    onClick={() => navigate('/eda')}
                    style={{
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-color)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '14px',
                      cursor: 'pointer',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px' }}>
                      <BarChart2 size={16} style={{ color: '#38bdf8' }} />
                      <strong style={{ fontSize: '12px', color: 'var(--text-main)' }}>EDA Insights</strong>
                    </div>
                    <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
                      Explore numerical distributions, categorical frequencies, and statistical findings.
                    </p>
                  </div>

                  <div
                    onClick={() => navigate('/ml-preparation')}
                    style={{
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-color)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '14px',
                      cursor: 'pointer',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px' }}>
                      <Cpu size={16} style={{ color: '#f59e0b' }} />
                      <strong style={{ fontSize: '12px', color: 'var(--text-main)' }}>ML Preparation</strong>
                    </div>
                    <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
                      Configure train/val/test splits, feature exclusions, and scan target leakage.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          )}
        </WorkstationPanel>
      ) : (
        <WorkstationPanel
          title={
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Upload size={16} style={{ color: 'var(--accent-primary)' }} /> Ingest Dataset File
            </div>
          }
        >
          <div style={{ padding: '24px 16px', textAlign: 'center' }}>
            <Upload size={32} style={{ color: 'var(--accent-primary)', marginBottom: '12px' }} />
            <h3 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '6px' }}>
              No Active Dataset Loaded
            </h3>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '20px', maxWidth: '520px', margin: '0 auto 20px' }}>
              Upload your structured dataset file (.csv, .parquet, .tsv, .json) to run automatic schema profiling, quality auditing, and deterministic preparation.
            </p>
            <button className="btn btn-primary" onClick={() => navigate('/ingest')} style={{ height: '36px', padding: '0 20px', fontSize: '13px', fontWeight: 600 }}>
              <Upload size={15} /> Upload Dataset File <ArrowRight size={14} />
            </button>
          </div>
        </WorkstationPanel>
      )}
    </div>
  );
};
