import React, { useEffect, useState } from 'react';
import { useDataset } from '../context/DatasetContext';
import { api } from '../api/client';
import { PreviewResponse } from '../types/api';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { DataGrid } from '../components/common/DataGrid';
import { PageHeader } from '../components/common/PageHeader';
import { StatMetric } from '../components/common/StatMetric';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { ContextInspector } from '../components/common/ContextInspector';
import { NoDatasetSelected } from '../components/common/NoDatasetSelected';
import { Tag, Eye, Info, RefreshCw } from 'lucide-react';
import { getProfileColRolesMap, getColumnRole } from '../utils/schemaUtils';

export const OverviewPage: React.FC = () => {
  const { datasetId, profile, isLoading: contextLoading, error: contextError, refreshDataset } = useDataset();
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedColumn, setSelectedColumn] = useState<string | null>(null);

  useEffect(() => {
    if (datasetId && !profile) {
      refreshDataset();
    }
  }, [datasetId, profile]);

  useEffect(() => {
    if (!datasetId) return;

    const loadPreview = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const prevData = await api.getDatasetPreview(datasetId, 15);
        setPreview(prevData);
      } catch (err: any) {
        setError(err.detail || err.message || 'Failed to fetch dataset head preview.');
      } finally {
        setIsLoading(false);
      }
    };

    loadPreview();
  }, [datasetId]);

  if (!datasetId) {
    return <NoDatasetSelected pageTitle="Dataset Overview & Schema Intelligence" />;
  }

  if (contextLoading && !profile) {
    return <LoadingSpinner message="Loading dataset schema intelligence..." />;
  }

  if (contextError || !profile) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <PageHeader
          title="Dataset Overview & Schema Intelligence"
          description={`ID: ${datasetId}`}
        />
        <ErrorMessage
          title="Profile Load Error"
          message={contextError || 'Dataset profile details could not be loaded.'}
          onRetry={refreshDataset}
        />
      </div>
    );
  }

  const datasetMetadata = profile.dataset_metadata || {};
  const datasetSummary = profile.dataset_summary || {};
  const schemaIntelligence = profile.schema_intelligence || {};
  const colRoles = getProfileColRolesMap(profile);

  const colDetails = selectedColumn ? {
    name: selectedColumn,
    role: getColumnRole(profile, selectedColumn),
    isTarget: schemaIntelligence.target_candidates?.includes(selectedColumn) || false,
    isId: schemaIntelligence.identifier_candidates?.includes(selectedColumn) || false,
    isDt: schemaIntelligence.datetime_candidates?.includes(selectedColumn) || false
  } : null;

  return (
    <div style={{ display: 'flex', gap: '16px', flex: 1 }}>
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <PageHeader
          title="Dataset Overview & Schema Intelligence"
          description={`ID: ${datasetMetadata.dataset_id || datasetId} | File: ${datasetMetadata.original_filename || 'Active Dataset'}`}
          actions={
            <button className="btn btn-secondary" onClick={() => refreshDataset()} title="Re-fetch schema intelligence">
              <RefreshCw size={13} /> Refresh Schema
            </button>
          }
        />

        {error && <ErrorMessage title="Preview Warning" message={error} />}

        <div className="grid-cols-4">
          <StatMetric
            label="Total Rows"
            value={datasetSummary.total_rows?.toLocaleString() ?? (datasetMetadata as any)?.row_count?.toLocaleString() ?? '0'}
            sub="Ingested row count"
          />
          <StatMetric
            label="Total Columns"
            value={datasetSummary.total_columns ?? Object.keys(colRoles).length ?? 0}
            sub="Inferred feature count"
          />
          <StatMetric
            label="Memory Footprint"
            value={datasetSummary.memory_estimate_mb ? `${datasetSummary.memory_estimate_mb.toFixed(2)} MB` : 'N/A'}
            sub="In-memory RAM usage"
          />
          <StatMetric
            label="Duplicate Rows"
            value={datasetSummary.duplicate_rows_count ?? 0}
            sub={(datasetSummary.duplicate_rows_count || 0) > 0 ? 'Cleaning recommended' : 'Clean (No duplicates)'}
          />
        </div>

        <WorkstationPanel
          title={
            <>
              <Tag size={15} /> Inferred Column Schema & Structural Roles
            </>
          }
        >
          <div className="table-container" style={{ maxHeight: '320px', overflowY: 'auto' }}>
            <table className="workstation-table">
              <thead>
                <tr>
                  <th>Column Name</th>
                  <th>Inferred Role</th>
                  <th>Target Candidate</th>
                  <th>Identifier Marker</th>
                  <th>Datetime Marker</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(colRoles).map(([col, role]) => {
                  const isTarget = schemaIntelligence.target_candidates?.includes(col);
                  const isId = schemaIntelligence.identifier_candidates?.includes(col);
                  const isDt = schemaIntelligence.datetime_candidates?.includes(col);
                  const isSelected = selectedColumn === col;

                  return (
                    <tr
                      key={col}
                      className={isSelected ? 'selected' : ''}
                      onClick={() => setSelectedColumn(col)}
                      style={{ cursor: 'pointer' }}
                    >
                      <td className="font-mono" style={{ fontWeight: 600, color: 'var(--text-main)' }}>{col}</td>
                      <td>
                        <span className="badge badge-info">{role}</span>
                      </td>
                      <td>
                        {isTarget ? (
                          <span className="badge badge-safe">Target Candidate</span>
                        ) : (
                          <span style={{ color: 'var(--text-dim)', fontSize: '11px' }}>-</span>
                        )}
                      </td>
                      <td>
                        {isId ? (
                          <span className="badge badge-review">Identifier</span>
                        ) : (
                          <span style={{ color: 'var(--text-dim)', fontSize: '11px' }}>-</span>
                        )}
                      </td>
                      <td>
                        {isDt ? (
                          <span className="badge badge-info">Datetime</span>
                        ) : (
                          <span style={{ color: 'var(--text-dim)', fontSize: '11px' }}>-</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </WorkstationPanel>

        <WorkstationPanel
          title={
            <>
              <Eye size={15} /> Dataset Head Record Preview (First 15 Rows)
            </>
          }
        >
          {isLoading ? (
            <LoadingSpinner message="Loading head preview..." />
          ) : preview ? (
            <DataGrid columns={preview.columns} data={preview.data} totalRows={preview.total_rows} />
          ) : (
            <p style={{ color: 'var(--text-muted)' }}>No preview available.</p>
          )}
        </WorkstationPanel>
      </div>

      {colDetails && (
        <ContextInspector title={`Column: ${colDetails.name}`} onClose={() => setSelectedColumn(null)}>
          <div>
            <span style={{ color: 'var(--text-dim)', fontSize: '10px', textTransform: 'uppercase', fontWeight: 600 }}>Inferred Role</span>
            <div style={{ marginTop: '2px' }}>
              <span className="badge badge-info">{colDetails.role}</span>
            </div>
          </div>

          <div>
            <span style={{ color: 'var(--text-dim)', fontSize: '10px', textTransform: 'uppercase', fontWeight: 600 }}>Structural Markers</span>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', marginTop: '4px' }}>
              {colDetails.isTarget && <span className="badge badge-safe">Target Candidate</span>}
              {colDetails.isId && <span className="badge badge-review">Primary Key / ID</span>}
              {colDetails.isDt && <span className="badge badge-info">Temporal Datetime</span>}
              {!colDetails.isTarget && !colDetails.isId && !colDetails.isDt && (
                <span style={{ color: 'var(--text-muted)', fontSize: '11px' }}>Regular Feature Column</span>
              )}
            </div>
          </div>

          <div style={{ padding: '8px', background: 'var(--bg-app)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)', marginTop: '8px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: 'var(--text-muted)', fontSize: '11px' }}>
              <Info size={13} /> Click any column in the schema table to inspect role properties.
            </div>
          </div>
        </ContextInspector>
      )}
    </div>
  );
};
