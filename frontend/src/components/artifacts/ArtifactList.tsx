import React, { useEffect, useState } from 'react';
import { api } from '../../api/client';
import { ArtifactMetadata } from '../../types/api';
import { ArtifactViewerModal } from './ArtifactViewerModal';
import { Eye, Copy, Download, Check, FileText, Table as TableIcon, Code as CodeIcon, ShieldCheck } from 'lucide-react';

interface ArtifactListProps {
  datasetId: string;
  preparationId: string;
  artifacts?: ArtifactMetadata[];
  checksums?: Record<string, string>;
  title?: string;
}

export const ArtifactList: React.FC<ArtifactListProps> = ({
  datasetId,
  preparationId,
  artifacts: initialArtifacts,
  checksums: initialChecksums,
  title
}) => {
  const [artifacts, setArtifacts] = useState<ArtifactMetadata[]>(initialArtifacts || []);
  const [checksums, setChecksums] = useState<Record<string, string>>(initialChecksums || {});
  const [isLoading, setIsLoading] = useState<boolean>(!initialArtifacts && !initialChecksums);
  const [error, setError] = useState<string | null>(null);

  // Modal active preview file
  const [activePreviewFile, setActivePreviewFile] = useState<string | null>(null);

  // Copy status per file
  const [copyFeedback, setCopyFeedback] = useState<Record<string, string>>({});

  useEffect(() => {
    if (initialArtifacts && initialArtifacts.length > 0) {
      setArtifacts(initialArtifacts);
      return;
    }

    if (!datasetId || !preparationId) return;

    let isMounted = true;
    const loadData = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const res = await api.getPrepArtifacts(datasetId, preparationId);
        if (!isMounted) return;
        setChecksums(res.checksums || {});
        if (res.artifacts && res.artifacts.length > 0) {
          setArtifacts(res.artifacts);
        } else {
          // Construct artifacts list from checksums if backend provided raw checksums map
          const constructed = Object.entries(res.checksums || {}).map(([fn, sha]) => {
            const ext = fn.split('.').pop()?.toLowerCase() || '';
            const artType = ext === 'json' ? 'json' : ext === 'csv' ? 'csv' : ext === 'py' ? 'python' : 'text';
            return {
              filename: fn,
              artifact_type: artType,
              size_bytes: 0,
              sha256: sha,
              preview_supported: ['json', 'csv', 'py', 'txt', 'md', 'log'].includes(ext),
              preview_endpoint: `/api/datasets/${datasetId}/preparations/${preparationId}/preview/${fn}`,
              download_endpoint: `/api/datasets/${datasetId}/preparations/${preparationId}/download/${fn}`
            };
          });
          setArtifacts(constructed);
        }
      } catch (err: any) {
        if (isMounted) {
          setError(err.detail || err.message || 'Failed to fetch preparation artifacts.');
        }
      } finally {
        if (isMounted) {
          setIsLoading(false);
        }
      }
    };

    loadData();

    return () => {
      isMounted = false;
    };
  }, [datasetId, preparationId, initialArtifacts]);

  const handleCopyDirect = async (filename: string) => {
    try {
      const data = await api.previewPrepArtifact(datasetId, preparationId, filename, 0, 1000);
      let contentToCopy = '';

      if (data.artifact_type === 'csv' || data.artifact_type === 'parquet') {
        contentToCopy = data.raw_preview_text || (data.rows ? data.rows.map(r => r.join(',')).join('\n') : '');
      } else if (data.artifact_type === 'json') {
        contentToCopy = data.content || JSON.stringify(data.parsed_json, null, 2);
      } else {
        contentToCopy = data.content || '';
      }

      await navigator.clipboard.writeText(contentToCopy);
      setCopyFeedback(prev => ({ ...prev, [filename]: 'Copied to clipboard' }));
      setTimeout(() => {
        setCopyFeedback(prev => {
          const next = { ...prev };
          delete next[filename];
          return next;
        });
      }, 2500);
    } catch (err) {
      setCopyFeedback(prev => ({ ...prev, [filename]: 'Copy failed' }));
      setTimeout(() => {
        setCopyFeedback(prev => {
          const next = { ...prev };
          delete next[filename];
          return next;
        });
      }, 2500);
    }
  };

  const formatBytes = (bytes: number): string => {
    if (!bytes || bytes === 0) return '';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  };

  if (isLoading) {
    return <div style={{ fontSize: '12px', color: 'var(--text-muted)', padding: '12px', textAlign: 'center' }}>Loading package artifacts...</div>;
  }

  if (error) {
    return <div style={{ fontSize: '12px', color: 'var(--status-risk)', padding: '8px' }}>{error}</div>;
  }

  const items = artifacts.length > 0 ? artifacts : Object.entries(checksums).map(([filename, sha]) => ({
    filename,
    artifact_type: filename.endsWith('.csv') ? 'csv' : filename.endsWith('.json') ? 'json' : filename.endsWith('.py') ? 'python' : 'text',
    size_bytes: 0,
    sha256: sha,
    preview_supported: true,
    preview_endpoint: '',
    download_endpoint: ''
  }));

  return (
    <div>
      {title && (
        <div style={{ fontSize: '13px', fontWeight: 700, marginBottom: '8px', color: 'var(--text-main)', display: 'flex', alignItems: 'center', gap: '6px' }}>
          <ShieldCheck size={14} style={{ color: 'var(--accent-primary)' }} /> {title}
        </div>
      )}

      <div className="table-container">
        <table className="workstation-table">
          <thead>
            <tr>
              <th>Artifact Filename</th>
              <th>Type / Size</th>
              <th>SHA-256 Checksum</th>
              <th style={{ textAlign: 'right' }}>Actions</th>
            </tr>
          </thead>
          <tbody>
            {items.length === 0 ? (
              <tr>
                <td colSpan={4} style={{ color: 'var(--text-muted)', textAlign: 'center', padding: '16px' }}>
                  No generated artifacts listed for this preparation run.
                </td>
              </tr>
            ) : (
              items.map((art) => {
                const downloadUrl = api.getArtifactDownloadUrl(datasetId, preparationId, art.filename);
                const feedback = copyFeedback[art.filename];

                return (
                  <tr key={art.filename}>
                    <td className="font-mono" style={{ fontWeight: 600 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        {art.filename.endsWith('.csv') || art.filename.endsWith('.parquet') ? (
                          <TableIcon size={14} style={{ color: 'var(--accent-primary)' }} />
                        ) : art.filename.endsWith('.json') ? (
                          <FileText size={14} style={{ color: 'var(--status-review)' }} />
                        ) : (
                          <CodeIcon size={14} style={{ color: 'var(--status-info)' }} />
                        )}
                        <span>{art.filename}</span>
                      </div>
                    </td>
                    <td>
                      <span className="badge badge-info font-mono" style={{ textTransform: 'uppercase', fontSize: '10px' }}>
                        {art.artifact_type}
                      </span>
                      {art.size_bytes > 0 && (
                        <span style={{ fontSize: '10px', color: 'var(--text-dim)', marginLeft: '6px' }}>
                          ({formatBytes(art.size_bytes)})
                        </span>
                      )}
                    </td>
                    <td className="font-mono" style={{ fontSize: '10px', color: 'var(--text-dim)' }}>
                      {art.sha256 ? `${art.sha256.slice(0, 16)}...` : 'N/A'}
                    </td>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: '6px' }}>
                        {feedback ? (
                          <span style={{ fontSize: '10px', color: 'var(--status-safe)', fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: '2px' }}>
                            <Check size={11} /> {feedback}
                          </span>
                        ) : null}

                        {/* PREVIEW BUTTON */}
                        <button
                          className="btn btn-secondary"
                          style={{ height: '24px', padding: '0 8px', fontSize: '11px', gap: '4px' }}
                          onClick={() => setActivePreviewFile(art.filename)}
                          title="Preview artifact contents in-app without downloading"
                        >
                          <Eye size={11} /> Preview
                        </button>

                        {/* COPY BUTTON */}
                        <button
                          className="btn btn-secondary"
                          style={{ height: '24px', padding: '0 8px', fontSize: '11px', gap: '4px' }}
                          onClick={() => handleCopyDirect(art.filename)}
                          title="Copy file contents to clipboard"
                        >
                          <Copy size={11} /> Copy
                        </button>

                        {/* DOWNLOAD BUTTON */}
                        <a
                          href={downloadUrl}
                          download={art.filename}
                          className="btn btn-primary"
                          style={{ height: '24px', padding: '0 8px', fontSize: '11px', textDecoration: 'none', display: 'inline-flex', alignItems: 'center', gap: '4px' }}
                          title="Download original artifact file"
                        >
                          <Download size={11} /> Download
                        </a>
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* PREVIEW MODAL */}
      {activePreviewFile && (
        <ArtifactViewerModal
          datasetId={datasetId}
          preparationId={preparationId}
          filename={activePreviewFile}
          onClose={() => setActivePreviewFile(null)}
        />
      )}
    </div>
  );
};
