import React from 'react';
import { useNavigate } from 'react-router-dom';
import { Database, Upload, LayoutDashboard } from 'lucide-react';
import { PageHeader } from './PageHeader';

interface NoDatasetSelectedProps {
  pageTitle?: string;
}

export const NoDatasetSelected: React.FC<NoDatasetSelectedProps> = ({ pageTitle }) => {
  const navigate = useNavigate();

  return (
    <div>
      {pageTitle && (
        <PageHeader
          title={pageTitle}
          description="Active dataset required to access this workstation module."
        />
      )}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          padding: '60px 20px',
          textAlign: 'center',
          background: 'var(--bg-panel)',
          border: '1px dashed var(--border-color)',
          borderRadius: 'var(--radius-md)',
          margin: '20px 0'
        }}
      >
        <Database size={40} style={{ color: 'var(--text-dim)', marginBottom: '16px' }} />
        <h3 style={{ fontSize: '16px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '8px' }}>
          No Active Dataset Selected
        </h3>
        <p style={{ fontSize: '12px', color: 'var(--text-muted)', maxWidth: '460px', marginBottom: '24px', lineHeight: 1.5 }}>
          This tool operates on an active dataset context. Please upload a raw dataset or select an ingested dataset from your Dashboard repository.
        </p>
        <div style={{ display: 'flex', gap: '12px' }}>
          <button className="btn btn-primary" onClick={() => navigate('/ingest')}>
            <Upload size={14} /> Ingest Dataset
          </button>
          <button className="btn btn-secondary" onClick={() => navigate('/dashboard')}>
            <LayoutDashboard size={14} /> Go to Dashboard
          </button>
        </div>
      </div>
    </div>
  );
};
