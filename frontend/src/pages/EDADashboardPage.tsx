import React, { useEffect, useState } from 'react';
import { useDataset } from '../context/DatasetContext';
import { api } from '../api/client';
import { EDAReport, EDAFinding } from '../types/api';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { StatusBadge } from '../components/common/StatusBadge';
import { PageHeader } from '../components/common/PageHeader';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { ContextInspector } from '../components/common/ContextInspector';
import { ChartRenderer } from '../components/charts/ChartRenderer';
import { NoDatasetSelected } from '../components/common/NoDatasetSelected';
import { BarChart2, Play, AlertCircle } from 'lucide-react';
import { getProfileColumns } from '../utils/schemaUtils';

export const EDADashboardPage: React.FC = () => {
  const { datasetId, selectedVersionId, currentVersionId, profile, setEDAVersion } = useDataset();
  const [report, setReport] = useState<EDAReport | null>(null);
  const [visualizations, setVisualizations] = useState<Record<string, any>>({});
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [severityFilter, setSeverityFilter] = useState<string>('ALL');
  const [activeTab, setActiveTab] = useState<'findings' | 'distributions' | 'correlations' | 'target'>('findings');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedFinding, setSelectedFinding] = useState<EDAFinding | null>(null);

  useEffect(() => {
    if (profile && profile.schema_intelligence?.target_candidates?.length > 0) {
      setTargetColumn(profile.schema_intelligence.target_candidates[0]);
    }
  }, [profile]);

  const loadCachedEDA = async () => {
    if (!datasetId) return;
    setIsLoading(true);
    setError(null);
    try {
      const rep = await api.getEDAReport(datasetId);
      setReport(rep);
      setEDAVersion(rep.metadata.dataset_version);
      if (rep.visualizations) {
        setVisualizations(rep.visualizations);
      }

      try {
        const vis = await api.getEDAVisualizations(datasetId);
        const visData = vis.visualizations || vis;
        if (visData && Object.keys(visData).length > 0) {
          setVisualizations(visData);
        }
      } catch (_) {}
    } catch (_) {
      setReport(null);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (datasetId) {
      loadCachedEDA();
    }
  }, [datasetId]);

  if (!datasetId) {
    return <NoDatasetSelected pageTitle="Exploratory Data Analysis & Statistical Insights" />;
  }

  const handleRunEDA = async () => {
    if (!datasetId) return;
    setIsAnalyzing(true);
    setError(null);
    try {
      const rep = await api.runEDA(datasetId, targetColumn || undefined, selectedVersionId || undefined);
      setReport(rep);
      setEDAVersion(rep.metadata.dataset_version);
      if (rep.visualizations) {
        setVisualizations(rep.visualizations);
      }

      try {
        const vis = await api.getEDAVisualizations(datasetId);
        const visData = vis.visualizations || vis;
        if (visData && Object.keys(visData).length > 0) {
          setVisualizations(visData);
        }
      } catch (_) {}
    } catch (err: any) {
      setError(err.detail || err.message || 'Exploratory Data Analysis execution failed.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  if (isLoading) return <LoadingSpinner message="Checking cached EDA report..." />;

  const analyzedVersion = report?.metadata?.dataset_version;
  const isVersionOutdated = analyzedVersion && currentVersionId && analyzedVersion !== currentVersionId;
  const allColumns = getProfileColumns(profile);
  const findings: EDAFinding[] = report?.findings || [];
  const filteredFindings = severityFilter === 'ALL'
    ? findings
    : findings.filter((f) => f.severity === severityFilter);

  const histograms = visualizations?.histograms || [];
  const boxplots = visualizations?.boxplots || [];
  const barCharts = visualizations?.bar_charts || [];
  const scatterPlots = visualizations?.scatter_plots || [];
  const heatmapPayload = visualizations?.correlation_heatmap;

  return (
    <div style={{ display: 'flex', gap: '16px', flex: 1 }}>
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <PageHeader
          title="Exploratory Data Analysis & Statistical Insights"
          description={`Deterministic statistical engine results for dataset version ${report?.metadata?.dataset_version || currentVersionId || selectedVersionId || 'v1'}`}
          actions={
            <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
              <select
                className="form-select"
                style={{ width: '160px', height: '32px' }}
                value={targetColumn}
                onChange={(e) => setTargetColumn(e.target.value)}
              >
                <option value="">-- Target Column --</option>
                {allColumns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>

              <button className="btn btn-primary" onClick={handleRunEDA} disabled={isAnalyzing}>
                <Play size={13} /> {isAnalyzing ? 'Running Engine...' : 'Run EDA Engine'}
              </button>
            </div>
          }
        />

        {isVersionOutdated && (
          <div
            style={{
              background: 'var(--status-review-bg)',
              border: '1px solid var(--status-review-border)',
              borderRadius: 'var(--radius-sm)',
              padding: '24px 16px',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '12px',
              textAlign: 'center'
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '14px', color: 'var(--status-review)' }}>
              <AlertCircle size={20} />
              <span>
                <strong>Stale Report:</strong> This EDA report belongs to a previous version ({analyzedVersion}).
              </span>
            </div>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)', margin: 0 }}>
              It is currently pending background regeneration or requires a manual rerun for the active version ({currentVersionId}).
            </p>
            <button className="btn btn-secondary" style={{ marginTop: '8px' }} onClick={handleRunEDA} disabled={isAnalyzing}>
              {isAnalyzing ? 'Regenerating...' : `Rerun for ${currentVersionId} Now`}
            </button>
          </div>
        )}

        {error && <ErrorMessage title="EDA Analysis Error" message={error} onRetry={handleRunEDA} />}

        {!report && !isVersionOutdated ? (
          <WorkstationPanel>
            <div style={{ textAlign: 'center', padding: '40px 16px' }}>
              <BarChart2 size={36} style={{ color: 'var(--accent-primary)', margin: '0 auto 12px' }} />
              <h3 style={{ fontSize: '15px', fontWeight: 700, marginBottom: '6px' }}>No EDA Report Generated Yet</h3>
              <p style={{ color: 'var(--text-muted)', fontSize: '12px', maxWidth: '440px', margin: '0 auto 16px' }}>
                Trigger deterministic statistical analysis to compute distributions, correlation heatmaps, missingness patterns, and evidence-validated findings.
              </p>
              <button className="btn btn-primary" onClick={handleRunEDA} disabled={isAnalyzing}>
                {isAnalyzing ? 'Analyzing Dataset...' : 'Run EDA Engine Now'}
              </button>
            </div>
          </WorkstationPanel>
        ) : report && !isVersionOutdated ? (
          <div>
            <div className="workstation-tabs">
              <button
                className={`workstation-tab-btn ${activeTab === 'findings' ? 'active' : ''}`}
                onClick={() => setActiveTab('findings')}
              >
                Validated Findings ({findings.length})
              </button>
              <button
                className={`workstation-tab-btn ${activeTab === 'distributions' ? 'active' : ''}`}
                onClick={() => setActiveTab('distributions')}
              >
                Distributions & Charts
              </button>
              <button
                className={`workstation-tab-btn ${activeTab === 'correlations' ? 'active' : ''}`}
                onClick={() => setActiveTab('correlations')}
              >
                Correlations & Heatmap
              </button>
              <button
                className={`workstation-tab-btn ${activeTab === 'target' ? 'active' : ''}`}
                onClick={() => setActiveTab('target')}
              >
                Target Associations
              </button>
            </div>

            {/* TAB 1: FINDINGS */}
            {activeTab === 'findings' && (
              <WorkstationPanel
                title={
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', width: '100%' }}>
                    <span>Evidence-Validated Insights & Findings</span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                      <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Severity:</span>
                      <select
                        className="form-select"
                        style={{ height: '26px', padding: '0 6px', fontSize: '11px', width: 'auto' }}
                        value={severityFilter}
                        onChange={(e) => setSeverityFilter(e.target.value)}
                      >
                        <option value="ALL">All Severities</option>
                        <option value="HIGH">HIGH</option>
                        <option value="MEDIUM">MEDIUM</option>
                        <option value="LOW">LOW</option>
                        <option value="INFO">INFO</option>
                      </select>
                    </div>
                  </div>
                }
              >
                {filteredFindings.length === 0 ? (
                  <p style={{ color: 'var(--text-muted)', padding: '16px', textAlign: 'center', fontSize: '12px' }}>
                    No findings matching severity filter '{severityFilter}'.
                  </p>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                    {filteredFindings.map((finding) => (
                      <div
                        key={finding.finding_id}
                        onClick={() => setSelectedFinding(finding)}
                        style={{
                          background: 'var(--bg-app)',
                          border: '1px solid var(--border-color)',
                          borderRadius: 'var(--radius-sm)',
                          padding: '12px 14px',
                          cursor: 'pointer'
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '6px' }}>
                          <div>
                            <span className="font-mono" style={{ fontSize: '10px', color: 'var(--text-dim)', marginRight: '6px' }}>
                              [{finding.rule_id}]
                            </span>
                            <strong style={{ fontSize: '13px', color: 'var(--text-main)' }}>{finding.title}</strong>
                          </div>
                          <StatusBadge status={finding.severity} />
                        </div>

                        <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '8px', lineHeight: 1.45 }}>
                          {finding.description}
                        </p>

                        <div style={{ fontSize: '11px', color: 'var(--accent-secondary)' }}>
                          <strong>Recommendation: </strong> {finding.recommendation}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </WorkstationPanel>
            )}

            {/* TAB 2: DISTRIBUTIONS */}
            {activeTab === 'distributions' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
                {histograms.length > 0 && (
                  <div>
                    <h4 style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '8px' }}>
                      Numerical Feature Histograms ({histograms.length})
                    </h4>
                    <div className="grid-cols-2">
                      {histograms.map((payload: any, idx: number) => (
                        <WorkstationPanel key={`hist_${payload.column || idx}`} title={`Histogram: ${payload.column}`}>
                          <ChartRenderer payload={payload} />
                        </WorkstationPanel>
                      ))}
                    </div>
                  </div>
                )}

                {boxplots.length > 0 && (
                  <div>
                    <h4 style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '8px' }}>
                      Numerical Feature Boxplots ({boxplots.length})
                    </h4>
                    <div className="grid-cols-2">
                      {boxplots.map((payload: any, idx: number) => (
                        <WorkstationPanel key={`box_${payload.column || idx}`} title={`Boxplot: ${payload.column}`}>
                          <ChartRenderer payload={payload} />
                        </WorkstationPanel>
                      ))}
                    </div>
                  </div>
                )}

                {barCharts.length > 0 && (
                  <div>
                    <h4 style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '8px' }}>
                      Categorical Frequency Bar Charts ({barCharts.length})
                    </h4>
                    <div className="grid-cols-2">
                      {barCharts.map((payload: any, idx: number) => (
                        <WorkstationPanel key={`bar_${payload.column || idx}`} title={`Bar Chart: ${payload.column}`}>
                          <ChartRenderer payload={payload} />
                        </WorkstationPanel>
                      ))}
                    </div>
                  </div>
                )}

                {scatterPlots.length > 0 && (
                  <div>
                    <h4 style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '8px' }}>
                      Bivariate Scatter Plots ({scatterPlots.length})
                    </h4>
                    <div className="grid-cols-2">
                      {scatterPlots.map((payload: any, idx: number) => (
                        <WorkstationPanel key={`scatter_${payload.feature_x}_${payload.feature_y}_${idx}`} title={`Scatter: ${payload.feature_x} vs ${payload.feature_y}`}>
                          <ChartRenderer payload={payload} />
                        </WorkstationPanel>
                      ))}
                    </div>
                  </div>
                )}

                {histograms.length === 0 && boxplots.length === 0 && barCharts.length === 0 && scatterPlots.length === 0 && (
                  <p style={{ color: 'var(--text-muted)', fontSize: '12px' }}>No visualization payloads available.</p>
                )}
              </div>
            )}

            {/* TAB 3: CORRELATIONS */}
            {activeTab === 'correlations' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                {heatmapPayload && (
                  <WorkstationPanel title="Feature Correlation Heatmap Matrix">
                    <ChartRenderer payload={heatmapPayload} />
                  </WorkstationPanel>
                )}

                <WorkstationPanel title="Strong Feature Correlations (|r| ≥ 0.85)">
                  {report.correlations?.strong_correlations?.length === 0 ? (
                    <p style={{ color: 'var(--text-muted)', fontSize: '12px' }}>No strong collinear feature pairs detected.</p>
                  ) : (
                    <div className="table-container">
                      <table className="workstation-table">
                        <thead>
                          <tr>
                            <th>Feature 1</th>
                            <th>Feature 2</th>
                            <th>Correlation (r)</th>
                            <th>Adjusted p-value</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(report.correlations?.strong_correlations || []).map((c: any, idx: number) => (
                            <tr key={idx}>
                              <td className="font-mono" style={{ fontWeight: 600 }}>{c.feature_1}</td>
                              <td className="font-mono" style={{ fontWeight: 600 }}>{c.feature_2}</td>
                              <td style={{ color: 'var(--status-risk)', fontWeight: 'bold' }}>{c.correlation?.toFixed(3)}</td>
                              <td className="font-mono">{c.adjusted_p_value?.toExponential(3)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </WorkstationPanel>
              </div>
            )}

            {/* TAB 4: TARGET ANALYSIS */}
            {activeTab === 'target' && (
              <WorkstationPanel title="Target Column Analysis & Feature Associations">
                {!report.target_analysis?.target_configured ? (
                  <p style={{ color: 'var(--text-muted)', fontSize: '12px' }}>
                    No target column configured. Select a target column from the top dropdown and rerun the EDA engine.
                  </p>
                ) : (
                  <div>
                    <div style={{ marginBottom: '14px', background: 'var(--bg-app)', padding: '12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                      <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                        Target: <strong className="font-mono" style={{ color: 'var(--accent-primary)' }}>{report.target_analysis.target_column}</strong> ({report.target_analysis.target_type})
                      </div>
                      {report.target_analysis.target_type === 'classification' && (
                        <div style={{ fontSize: '12px', marginTop: '4px' }}>
                          Class Imbalance Ratio: <strong>{report.target_analysis.imbalance_ratio?.toFixed(2)}:1</strong>
                        </div>
                      )}
                      {report.target_analysis.target_type === 'regression' && (
                        <div style={{ fontSize: '12px', marginTop: '4px' }}>
                          Skewness: <strong>{report.target_analysis.skewness?.toFixed(2)}</strong> | Mean:{' '}
                          {report.target_analysis.mean?.toFixed(2)} | Std: {report.target_analysis.std?.toFixed(2)}
                        </div>
                      )}
                    </div>

                    {report.target_analysis.excluded_identifiers && report.target_analysis.excluded_identifiers.length > 0 && (
                      <div
                        style={{
                          background: 'var(--status-review-bg)',
                          border: '1px solid var(--status-review-border)',
                          borderRadius: 'var(--radius-sm)',
                          padding: '10px 14px',
                          marginBottom: '14px'
                        }}
                      >
                        <div style={{ fontWeight: 600, fontSize: '12px', color: 'var(--status-review)', marginBottom: '4px' }}>
                          Excluded Identifiers / High-Cardinality Columns ({report.target_analysis.excluded_identifiers.length})
                        </div>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                          {report.target_analysis.excluded_identifiers.map((item: any, i: number) => (
                            <div key={i} style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                              <strong className="font-mono">{item.feature}</strong>: {item.reason}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    <h4 style={{ fontSize: '12px', fontWeight: 600, marginBottom: '8px' }}>Feature Associations:</h4>
                    <div className="table-container">
                      <table className="workstation-table">
                        <thead>
                          <tr>
                            <th>Feature Name</th>
                            <th>Statistical Test</th>
                            <th>Effect Size</th>
                            <th>Adjusted p-val (FDR)</th>
                            <th>Significant?</th>
                            <th>Effect Severity</th>
                            <th>Interpretation</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(report.target_analysis.associations_with_features || []).map((assoc: any, idx: number) => (
                            <tr key={idx}>
                              <td className="font-mono" style={{ fontWeight: 600 }}>{assoc.feature}</td>
                              <td style={{ fontWeight: 500 }}>{assoc.test_name || assoc.method || 'Correlation / Test'}</td>
                              <td className="font-mono">{assoc.effect_size !== undefined ? assoc.effect_size.toFixed(4) : (assoc.association !== undefined ? assoc.association.toFixed(4) : 'N/A')}</td>
                              <td className="font-mono">
                                {assoc.adjusted_p_value !== undefined && assoc.adjusted_p_value !== null
                                  ? (assoc.adjusted_p_value < 0.001 ? assoc.adjusted_p_value.toExponential(3) : assoc.adjusted_p_value.toFixed(4))
                                  : 'N/A'}
                              </td>
                              <td>{assoc.is_statistically_significant ? 'YES' : 'NO'}</td>
                              <td>
                                <StatusBadge status={assoc.effect_severity || (assoc.is_statistically_significant ? 'MEDIUM' : 'LOW')} />
                              </td>
                              <td style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                                {assoc.interpretation || 'No interpretation tag'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </WorkstationPanel>
            )}
          </div>
        ) : null}
      </div>

      {selectedFinding && (
        <ContextInspector title={`Finding: ${selectedFinding.rule_id}`} onClose={() => setSelectedFinding(null)}>
          <div>
            <span style={{ color: 'var(--text-dim)', fontSize: '10px', textTransform: 'uppercase', fontWeight: 600 }}>Rule Title</span>
            <div style={{ marginTop: '2px', fontWeight: 600, color: 'var(--text-main)' }}>{selectedFinding.title}</div>
          </div>

          <div>
            <span style={{ color: 'var(--text-dim)', fontSize: '10px', textTransform: 'uppercase', fontWeight: 600 }}>Severity Rating</span>
            <div style={{ marginTop: '2px' }}>
              <StatusBadge status={selectedFinding.severity} />
            </div>
          </div>

          <div>
            <span style={{ color: 'var(--text-dim)', fontSize: '10px', textTransform: 'uppercase', fontWeight: 600 }}>Analytical Evidence Payload</span>
            <pre className="font-mono" style={{ background: 'var(--bg-app)', padding: '8px', borderRadius: 'var(--radius-sm)', fontSize: '10px', marginTop: '4px', overflowX: 'auto' }}>
              {JSON.stringify(selectedFinding.evidence, null, 2)}
            </pre>
          </div>

          <div>
            <span style={{ color: 'var(--text-dim)', fontSize: '10px', textTransform: 'uppercase', fontWeight: 600 }}>Action Recommendation</span>
            <div style={{ fontSize: '11px', color: 'var(--accent-secondary)', marginTop: '2px' }}>
              {selectedFinding.recommendation}
            </div>
          </div>
        </ContextInspector>
      )}
    </div>
  );
};
