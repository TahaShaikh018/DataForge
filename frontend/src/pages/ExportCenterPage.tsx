import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDataset } from '../context/DatasetContext';
import { api } from '../api/client';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { PageHeader } from '../components/common/PageHeader';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { NoDatasetSelected } from '../components/common/NoDatasetSelected';
import { ArtifactList } from '../components/artifacts/ArtifactList';
import { Download, FileText, ArrowRight } from 'lucide-react';

export const ExportCenterPage: React.FC = () => {
  const navigate = useNavigate();
  const { datasetId } = useDataset();
  const [preparations, setPreparations] = useState<any[]>([]);
  const [selectedPrepId, setSelectedPrepId] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!datasetId) {
      setIsLoading(false);
      return;
    }

    let isMounted = true;

    const loadPreps = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const res: any = await api.listPreparations(datasetId);
        if (!isMounted) return;
        const preps = Array.isArray(res) ? res : (res.preparations || []);
        setPreparations(preps);
        if (preps.length > 0) {
          const latestId = preps[preps.length - 1].preparation_id;
          setSelectedPrepId(latestId);
        } else {
          setSelectedPrepId('');
        }
      } catch (err: any) {
        if (!isMounted) return;
        setError(err.detail || err.message || 'Failed to load preparation packages.');
        setPreparations([]);
      } finally {
        if (isMounted) {
          setIsLoading(false);
        }
      }
    };

    loadPreps();

    return () => {
      isMounted = false;
    };
  }, [datasetId]);

  if (!datasetId) {
    return <NoDatasetSelected pageTitle="Artifact Package Export Center" />;
  }

  if (isLoading) {
    return <LoadingSpinner message="Fetching generated artifact packages..." />;
  }

  const activePrep = preparations.find((p) => p.preparation_id === selectedPrepId);

  return (
    <div>
      <PageHeader
        title="Artifact Package Export Center"
        description="Inspect, copy, and download verified final datasets, standalone Python preprocessing pipelines, and SHA-256 manifests."
      />

      {error && (
        <ErrorMessage
          title="Export Center Notice"
          message={error}
        />
      )}

      {preparations.length === 0 ? (
        <WorkstationPanel>
          <div style={{ textAlign: 'center', padding: '36px 16px' }}>
            <Download size={36} style={{ color: 'var(--accent-primary)', margin: '0 auto 12px' }} />
            <h3 style={{ fontSize: '15px', fontWeight: 700, marginBottom: '6px' }}>No Preparation Packages Available Yet</h3>
            <p style={{ color: 'var(--text-muted)', fontSize: '12px', maxWidth: '460px', margin: '0 auto 16px', lineHeight: 1.5 }}>
              No preparation run packages have been executed for dataset <code className="font-mono">{datasetId}</code>. Run the Final Dataset Preparation Gate first to build exportable production artifacts and checksum manifests.
            </p>
            <button
              className="btn btn-primary"
              onClick={() => navigate('/prep-gate')}
            >
              Go to Final Prep Gate <ArrowRight size={13} />
            </button>
          </div>
        </WorkstationPanel>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <WorkstationPanel>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
              <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)' }}>Select Preparation Package:</span>
              <select
                className="form-select font-mono"
                style={{ width: '420px', height: '32px' }}
                value={selectedPrepId}
                onChange={(e) => setSelectedPrepId(e.target.value)}
              >
                {preparations.map((p) => (
                  <option key={p.preparation_id} value={p.preparation_id}>
                    {p.preparation_id} ({p.preparation_mode || p.mode} - {p.validation_status || p.status})
                  </option>
                ))}
              </select>
            </div>
          </WorkstationPanel>

          {activePrep && (
            <WorkstationPanel
              title={
                <>
                  <FileText size={15} /> Export Package Artifact Inventory (<code className="font-mono">{activePrep.preparation_id}</code>)
                </>
              }
            >
              <ArtifactList
                datasetId={datasetId}
                preparationId={activePrep.preparation_id}
              />
            </WorkstationPanel>
          )}
        </div>
      )}
    </div>
  );
};

