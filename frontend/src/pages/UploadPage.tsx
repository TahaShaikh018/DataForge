import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { api, UploadProgressEvent } from '../api/client';
import { useDataset } from '../context/DatasetContext';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { PageHeader } from '../components/common/PageHeader';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { WorkflowStepper } from '../components/common/WorkflowStepper';
import { Upload, FileText, ShieldCheck } from 'lucide-react';

export const UploadPage: React.FC = () => {
  const navigate = useNavigate();
  const [file, setFile] = useState<File | null>(null);
  const [progress, setProgress] = useState<UploadProgressEvent | null>(null);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const { setActiveDataset } = useDataset();

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setError(null);
      setProgress(null);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setFile(e.dataTransfer.files[0]);
      setError(null);
      setProgress(null);
    }
  };

  const handleUploadSubmit = async () => {
    if (!file) return;

    setIsUploading(true);
    setError(null);

    try {
      const result = await api.uploadDataset(file, (evt) => {
        setProgress(evt);
      });

      const newId = result.dataset_metadata.dataset_id;
      await setActiveDataset(newId, 'v1');
      setIsUploading(false);
      navigate('/overview');
    } catch (err: any) {
      setIsUploading(false);
      setError(err.detail || err.message || 'File upload failed. Ensure format is CSV, Parquet, TSV, or JSON.');
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <PageHeader
        title="Dataset Ingestion & Schema Profiler"
        description="Upload raw structured dataset files for deterministic schema detection and risk audit."
      />

      <WorkflowStepper currentStep={1} />

      {error && <ErrorMessage title="Upload Error" message={error} />}

      <div className="grid-cols-3">
        <div style={{ gridColumn: 'span 2' }}>
          <WorkstationPanel
            title={
              <>
                <Upload size={15} style={{ color: 'var(--accent-primary)' }} /> Ingest Dataset File
              </>
            }
          >
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
              style={{
                border: '1px dashed var(--border-color)',
                borderRadius: 'var(--radius-md)',
                padding: '36px 16px',
                textAlign: 'center',
                background: 'var(--bg-app)',
                cursor: 'pointer',
                transition: 'all 0.15s ease'
              }}
              onClick={() => document.getElementById('fileInput')?.click()}
            >
              <input
                id="fileInput"
                type="file"
                accept=".csv,.parquet,.tsv,.json"
                style={{ display: 'none' }}
                onChange={handleFileChange}
              />
              <Upload size={32} style={{ color: 'var(--accent-primary)', marginBottom: '10px' }} />
              <h3 style={{ fontSize: '14px', fontWeight: 600, color: 'var(--text-main)', marginBottom: '4px' }}>
                {file ? file.name : 'Select file or drag and drop into workstation'}
              </h3>
              <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                {file ? `File size: ${(file.size / 1024).toFixed(1)} KB` : 'Supported formats: .csv, .parquet, .tsv, .json (max 500MB)'}
              </p>
            </div>

            {file && (
              <div style={{ marginTop: '14px', padding: '12px', background: 'var(--bg-control)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <FileText size={15} style={{ color: 'var(--accent-primary)' }} />
                    <span style={{ fontWeight: 600, fontSize: '12px', color: 'var(--text-main)' }}>{file.name}</span>
                  </div>
                  <span className="font-mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    {(file.size / (1024 * 1024)).toFixed(2)} MB
                  </span>
                </div>

                {progress && (
                  <div style={{ marginTop: '10px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', marginBottom: '4px', color: 'var(--text-muted)' }}>
                      <span>{progress.status}</span>
                      <span>{progress.progressPct}%</span>
                    </div>
                    <div style={{ width: '100%', height: '4px', background: 'var(--border-color)', borderRadius: '2px', overflow: 'hidden' }}>
                      <div
                        style={{
                          width: `${progress.progressPct}%`,
                          height: '100%',
                          background: 'var(--accent-primary)',
                          transition: 'width 0.2s ease'
                        }}
                      />
                    </div>
                  </div>
                )}

                <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '12px' }}>
                  <button className="btn btn-primary" onClick={handleUploadSubmit} disabled={isUploading}>
                    {isUploading ? 'Uploading & Profiling...' : 'Upload & Run Schema Intelligence'}
                  </button>
                </div>
              </div>
            )}
          </WorkstationPanel>
        </div>

        <div>
          <WorkstationPanel
            title={
              <>
                <ShieldCheck size={15} style={{ color: 'var(--status-safe)' }} /> Ingestion Specifications
              </>
            }
          >
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: '11px', color: 'var(--text-muted)' }}>
              <div>
                <strong style={{ color: 'var(--text-main)', fontSize: '12px' }}>Automatic Schema Intelligence:</strong>
                <p style={{ marginTop: '2px' }}>Detects column types, structural roles (numerical, categorical, datetime, text), target candidates, and ID markers.</p>
              </div>
              <div>
                <strong style={{ color: 'var(--text-main)', fontSize: '12px' }}>Deterministic Quality Check:</strong>
                <p style={{ marginTop: '2px' }}>Scans for exact missing value counts, duplicate rows, infinite values, and data type inconsistencies upon upload.</p>
              </div>
              <div>
                <strong style={{ color: 'var(--text-main)', fontSize: '12px' }}>Version Control Initialization:</strong>
                <p style={{ marginTop: '2px' }}>Creates version <code className="font-mono">v1</code> with SHA256 checksum and immutable raw storage back-up.</p>
              </div>
            </div>
          </WorkstationPanel>
        </div>
      </div>
    </div>
  );
};
