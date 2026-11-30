import React, { useEffect, useState } from 'react';
import { useDataset } from '../context/DatasetContext';
import { api } from '../api/client';
import { PreparationRecord } from '../types/api';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { StatusBadge } from '../components/common/StatusBadge';
import { PageHeader } from '../components/common/PageHeader';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { NoDatasetSelected } from '../components/common/NoDatasetSelected';
import { History } from 'lucide-react';

export const PrepHistoryPage: React.FC = () => {
  const { datasetId } = useDataset();
  const [preparations, setPreparations] = useState<PreparationRecord[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!datasetId) return;

    const loadHistory = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const res = await api.listPreparations(datasetId);
        setPreparations(res.preparations || []);
      } catch (err: any) {
        setError(err.detail || err.message || 'Failed to fetch preparation history.');
      } finally {
        setIsLoading(false);
      }
    };

    loadHistory();
  }, [datasetId]);

  if (!datasetId) {
    return <NoDatasetSelected pageTitle="Preparation Run History Catalog" />;
  }

  if (isLoading) return <LoadingSpinner message="Loading preparation run history..." />;
  if (error) return <ErrorMessage title="History Error" message={error} />;

  return (
    <div>
      <PageHeader
        title="Preparation Run History Catalog"
        description={`Immutable record of past dataset preparation runs for dataset ${datasetId}`}
      />

      <WorkstationPanel
        title={
          <>
            <History size={15} /> Execution Logs & Preparation Runs
          </>
        }
      >
        {preparations.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', padding: '20px', textAlign: 'center', fontSize: '12px' }}>
            No past preparations created for this dataset yet.
          </p>
        ) : (
          <div className="table-container">
            <table className="workstation-table">
              <thead>
                <tr>
                  <th>Preparation ID</th>
                  <th>Source Version</th>
                  <th>Mode</th>
                  <th>Readiness Status</th>
                  <th>Created At</th>
                  <th>Artifact Count</th>
                </tr>
              </thead>
              <tbody>
                {preparations.map((prep) => (
                  <tr key={prep.preparation_id}>
                    <td className="font-mono" style={{ fontWeight: 600, color: 'var(--accent-primary)' }}>
                      {prep.preparation_id}
                    </td>
                    <td className="font-mono">{prep.source_version_id}</td>
                    <td style={{ fontWeight: 600 }}>{prep.mode}</td>
                    <td>
                      <StatusBadge status={prep.status} />
                    </td>
                    <td style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      {prep.created_at ? new Date(prep.created_at).toLocaleString() : 'N/A'}
                    </td>
                    <td>{Object.keys(prep.artifact_paths || {}).length} files</td>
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
