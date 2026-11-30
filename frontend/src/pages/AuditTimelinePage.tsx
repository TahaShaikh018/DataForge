import React, { useEffect, useState } from 'react';
import { useDataset } from '../context/DatasetContext';
import { api } from '../api/client';
import { AuditLogEntry, LineageTree } from '../types/api';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { StatusBadge } from '../components/common/StatusBadge';
import { PageHeader } from '../components/common/PageHeader';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { NoDatasetSelected } from '../components/common/NoDatasetSelected';
import { GitBranch, Clock, Cpu } from 'lucide-react';

export const AuditTimelinePage: React.FC = () => {
  const { datasetId } = useDataset();
  const [lineage, setLineage] = useState<LineageTree | null>(null);
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);
  const [preparations, setPreparations] = useState<any[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!datasetId) return;

    const loadAuditData = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const [lin, logs, prepsRes] = await Promise.all([
          api.getLineage(datasetId),
          api.getAuditLog(datasetId),
          api.listPreparations(datasetId).catch(() => ({ preparations: [] }))
        ]);
        setLineage(lin);
        setAuditLogs(logs?.audit_logs || []);
        setPreparations(prepsRes?.preparations || []);
      } catch (err: any) {
        setError(err.detail || err.message || 'Failed to load audit history.');
      } finally {
        setIsLoading(false);
      }
    };

    loadAuditData();
  }, [datasetId]);

  if (!datasetId) {
    return <NoDatasetSelected pageTitle="Dataset Lineage & Audit Log Timeline" />;
  }

  if (isLoading) return <LoadingSpinner message="Loading audit history & lineage..." />;
  if (error) return <ErrorMessage title="Audit History Error" message={error} />;

  const rawVers = lineage?.versions || [];
  const versionList = Array.isArray(rawVers) ? rawVers : Object.values(rawVers);
  const completeVersions = versionList.filter((v: any) => v.is_complete_dataset === true && !v.is_ml_artifact && v.status === 'VALID');

  return (
    <div>
      <PageHeader
        title="Dataset Lineage & Audit Log Timeline"
        description={`Complete provenance history and version tree for dataset ${datasetId}`}
      />

      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        {/* SECTION 1: COMPLETE DATASET VERSION TREE */}
        <WorkstationPanel
          title={
            <>
              <GitBranch size={15} /> Dataset Provenance Version Tree (Complete Datasets)
            </>
          }
        >
          {completeVersions.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', fontSize: '12px' }}>No complete dataset versions found.</p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {completeVersions.map((ver: any, idx: number) => {
                const rows = ver.rows_count ?? ver.rows ?? 0;
                const cols = ver.columns_count ?? ver.cols ?? 0;
                const dateStr = ver.created_at || ver.timestamp;
                const formattedDate = dateStr ? new Date(dateStr).toLocaleString() : 'N/A';
                const op = ver.applied_transformation?.operation || ver.applied_transformation?.type || ver.applied_operation?.operation || 'Raw Ingestion';

                return (
                  <div
                    key={ver.version_id || idx}
                    style={{
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-color)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '10px 14px',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between'
                    }}
                  >
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span className="badge badge-info font-mono">
                          {ver.version_id}
                        </span>
                        {ver.version_kind && (
                          <span style={{ fontSize: '10px', color: 'var(--accent-primary)', textTransform: 'uppercase', fontWeight: 600 }}>
                            [{ver.version_kind}]
                          </span>
                        )}
                        {ver.parent_version_id && (
                          <span style={{ fontSize: '11px', color: 'var(--text-dim)' }}>
                            (Derived from {ver.parent_version_id})
                          </span>
                        )}
                      </div>
                      <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '4px' }}>
                        Applied Operation: <strong>{op}</strong>
                      </div>
                    </div>

                    <div style={{ textAlign: 'right', fontSize: '11px' }}>
                      <div style={{ fontWeight: 600 }}>
                        {rows.toLocaleString()} rows × {cols} cols
                      </div>
                      <div style={{ color: 'var(--text-dim)', fontSize: '10px' }}>
                        {formattedDate}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </WorkstationPanel>

        {/* SECTION 2: ML PREPARATION LINEAGE & ARTIFACT RUNS */}
        <WorkstationPanel
          title={
            <>
              <Cpu size={15} /> ML Preparation Runs & Artifact Lineage
            </>
          }
        >
          {preparations.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', padding: '12px', fontSize: '12px' }}>
              No ML preparation runs executed yet. Preparation outputs are stored under the preparations namespace.
            </p>
          ) : (
            <div className="table-container">
              <table className="workstation-table">
                <thead>
                  <tr>
                    <th>Preparation ID</th>
                    <th>Created At</th>
                    <th>Mode</th>
                    <th>Validation Status</th>
                  </tr>
                </thead>
                <tbody>
                  {preparations.map((prep: any) => (
                    <tr key={prep.preparation_id}>
                      <td className="font-mono" style={{ fontSize: '11px', fontWeight: 600 }}>{prep.preparation_id}</td>
                      <td style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                        {prep.created_at ? new Date(prep.created_at).toLocaleString() : 'N/A'}
                      </td>
                      <td>
                        <span className="badge badge-secondary" style={{ fontSize: '10px' }}>
                          {prep.preparation_mode || 'ML_TRAINING'}
                        </span>
                      </td>
                      <td>
                        <StatusBadge status={prep.validation_status || 'PASS'} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </WorkstationPanel>

        {/* SECTION 3: AUDIT EVENT LOG */}
        <WorkstationPanel
          title={
            <>
              <Clock size={15} /> Audit Log Event Log
            </>
          }
        >
          {auditLogs.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', padding: '12px', fontSize: '12px' }}>
              No cleaning transformation events logged yet.
            </p>
          ) : (
            <div className="table-container">
              <table className="workstation-table">
                <thead>
                  <tr>
                    <th>Event ID</th>
                    <th>Timestamp</th>
                    <th>Operation</th>
                    <th>Target Columns</th>
                    <th>Affected Cells</th>
                    <th>Input → Output Version</th>
                    <th>Risk Tier</th>
                  </tr>
                </thead>
                <tbody>
                  {auditLogs.map((log: any) => {
                    const eventId = log.event_id || log.audit_id || 'N/A';
                    const timeVal = log.timestamp || log.execution_timestamp;
                    const cols = log.target_columns || log.affected_columns || [];
                    const colStr = Array.isArray(cols) ? cols.join(', ') : String(cols);
                    const cells = log.affected_cells ?? log.affected_cells_count ?? 0;
                    const removedRows = log.removed_rows ?? 0;
                    const rLevel = log.risk_level || log.risk_tier || log.risk || 'REVIEW';
                    const normRisk = rLevel === 'HIGH-RISK' ? 'HIGH_RISK' : rLevel;
                    const inVer = log.source_version_id || log.input_version_id || 'N/A';
                    const outVer = log.output_version_id || 'N/A';

                    return (
                      <tr key={eventId}>
                        <td className="font-mono" style={{ fontSize: '11px' }}>{eventId}</td>
                        <td style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                          {timeVal ? new Date(timeVal).toLocaleString() : 'N/A'}
                        </td>
                        <td style={{ fontWeight: 600 }}>{log.operation}</td>
                        <td className="font-mono" style={{ fontSize: '11px' }}>
                          {colStr || 'Dataset-wide'}
                        </td>
                        <td>
                          {cells}
                          {removedRows > 0 && (
                            <div style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
                              (-{removedRows} rows)
                            </div>
                          )}
                        </td>
                        <td className="font-mono" style={{ fontSize: '11px' }}>
                          {inVer} → <strong>{outVer}</strong>
                        </td>
                        <td>
                          <StatusBadge status={normRisk} />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </WorkstationPanel>
      </div>
    </div>
  );
};

