import React, { useEffect, useState, useMemo } from 'react';
import { api } from '../../api/client';
import { ArtifactPreviewResponse } from '../../types/api';
import { X, Copy, Download, Search, Check, ChevronRight, ChevronDown, Table as TableIcon, FileText, Code as CodeIcon, AlertCircle, RefreshCw } from 'lucide-react';

interface ArtifactViewerModalProps {
  datasetId: string;
  preparationId: string;
  filename: string;
  onClose: () => void;
}

export const ArtifactViewerModal: React.FC<ArtifactViewerModalProps> = ({
  datasetId,
  preparationId,
  filename,
  onClose
}) => {
  const [preview, setPreview] = useState<ArtifactPreviewResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Pagination for CSV
  const [offset, setOffset] = useState<number>(0);
  const [limit] = useState<number>(100);

  // Search filter inside modal
  const [searchTerm, setSearchTerm] = useState<string>('');

  // Copy status feedback
  const [copiedStatus, setCopiedStatus] = useState<string | null>(null);

  // JSON Expand/Collapse state
  const [collapsedNodes, setCollapsedNodes] = useState<Record<string, boolean>>({});

  const downloadUrl = api.getArtifactDownloadUrl(datasetId, preparationId, filename);

  const fetchPreview = async (currentOffset: number) => {
    setIsLoading(true);
    setError(null);
    try {
      const data = await api.previewPrepArtifact(datasetId, preparationId, filename, currentOffset, limit);
      setPreview(data);
    } catch (err: any) {
      setError(err.detail || err.message || 'Failed to load file preview.');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchPreview(offset);
  }, [datasetId, preparationId, filename, offset]);

  // Handle Copy to Clipboard
  const handleCopy = async (customContent?: string, label: string = 'Copied to clipboard') => {
    let textToCopy = customContent;

    if (textToCopy === undefined) {
      if (!preview) return;
      if (preview.artifact_type === 'csv' || preview.artifact_type === 'parquet') {
        textToCopy = preview.raw_preview_text || (preview.rows ? preview.rows.map(r => r.join(',')).join('\n') : '');
      } else if (preview.artifact_type === 'json') {
        textToCopy = preview.content || JSON.stringify(preview.parsed_json, null, 2);
      } else {
        textToCopy = preview.content || '';
      }
    }

    try {
      await navigator.clipboard.writeText(textToCopy);
      setCopiedStatus(label);
      setTimeout(() => {
        setCopiedStatus(null);
      }, 2500);
    } catch (err) {
      setCopiedStatus('Failed to copy to clipboard');
      setTimeout(() => setCopiedStatus(null), 2500);
    }
  };

  const formatBytes = (bytes: number): string => {
    if (!bytes || bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  const toggleNode = (nodePath: string) => {
    setCollapsedNodes(prev => ({
      ...prev,
      [nodePath]: !prev[nodePath]
    }));
  };

  // Filtered rows for CSV preview
  const filteredRows = useMemo(() => {
    if (!preview || !preview.rows) return [];
    if (!searchTerm.trim()) return preview.rows;
    const term = searchTerm.toLowerCase();
    return preview.rows.filter(row => row.some(cell => cell.toLowerCase().includes(term)));
  }, [preview, searchTerm]);

  // JSON Tree Renderer with Expand/Collapse & Search
  const renderJsonTree = (data: any, path: string = 'root', depth: number = 0) => {
    if (data === null) return <span style={{ color: '#ce9178' }}>null</span>;
    if (typeof data === 'boolean') return <span style={{ color: '#569cd6' }}>{data.toString()}</span>;
    if (typeof data === 'number') return <span style={{ color: '#b5cea8' }}>{data}</span>;
    if (typeof data === 'string') {
      if (searchTerm && data.toLowerCase().includes(searchTerm.toLowerCase())) {
        return <span style={{ color: '#ce9178', background: '#515c6b', padding: '0 2px' }}>"{data}"</span>;
      }
      return <span style={{ color: '#ce9178' }}>"{data}"</span>;
    }

    const isArray = Array.isArray(data);
    const keys = Object.keys(data);
    const isCollapsed = collapsedNodes[path] ?? false;

    if (keys.length === 0) {
      return <span>{isArray ? '[]' : '{}'}</span>;
    }

    return (
      <div style={{ marginLeft: depth > 0 ? '16px' : '0' }}>
        <div
          onClick={() => toggleNode(path)}
          style={{
            cursor: 'pointer',
            display: 'inline-flex',
            alignItems: 'center',
            gap: '4px',
            color: '#9cdcfe',
            userSelect: 'none',
            fontSize: '12px'
          }}
        >
          {isCollapsed ? <ChevronRight size={13} /> : <ChevronDown size={13} />}
          <span style={{ fontWeight: 600 }}>{isArray ? `Array(${keys.length})` : `Object(${keys.length})`}</span>
          {isCollapsed && <span style={{ color: 'var(--text-dim)', fontSize: '11px' }}>{isArray ? ' [...]' : ' {...}'}</span>}
        </div>

        {!isCollapsed && (
          <div style={{ paddingLeft: '8px', borderLeft: '1px solid rgba(255,255,255,0.1)', marginTop: '2px' }}>
            {keys.map(key => {
              const val = data[key];
              const currentPath = `${path}.${key}`;
              return (
                <div key={key} style={{ margin: '2px 0', fontSize: '12px', fontFamily: 'var(--font-mono)' }}>
                  <span style={{ color: '#9cdcfe', marginRight: '6px' }}>"{key}":</span>
                  {typeof val === 'object' && val !== null ? (
                    renderJsonTree(val, currentPath, depth + 1)
                  ) : (
                    renderJsonTree(val, currentPath, depth + 1)
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  return (
    <div
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        bottom: 0,
        backgroundColor: 'rgba(0, 0, 0, 0.75)',
        backdropFilter: 'blur(3px)',
        zIndex: 1000,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '24px'
      }}
      onClick={onClose}
    >
      <div
        style={{
          background: 'var(--bg-panel)',
          border: '1px solid var(--border-color)',
          borderRadius: 'var(--radius-lg)',
          width: '100%',
          maxWidth: '1100px',
          maxHeight: '90vh',
          display: 'flex',
          flexDirection: 'column',
          boxShadow: 'var(--shadow-panel)',
          overflow: 'hidden'
        }}
        onClick={e => e.stopPropagation()}
      >
        {/* MODAL HEADER */}
        <div
          style={{
            padding: '16px 20px',
            borderBottom: '1px solid var(--border-color)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            background: 'var(--bg-panel-header)'
          }}
        >
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              {filename.endsWith('.csv') || filename.endsWith('.parquet') ? (
                <TableIcon size={18} style={{ color: 'var(--accent-primary)' }} />
              ) : filename.endsWith('.json') ? (
                <FileText size={18} style={{ color: 'var(--status-review)' }} />
              ) : (
                <CodeIcon size={18} style={{ color: 'var(--status-info)' }} />
              )}
              <h3 className="font-mono" style={{ fontSize: '15px', fontWeight: 700, margin: 0, color: 'var(--text-main)' }}>
                {filename}
              </h3>
            </div>
            <div style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '2px' }}>
              File Type: <strong style={{ textTransform: 'uppercase' }}>{preview?.artifact_type || 'Unknown'}</strong>
              {preview?.size_bytes ? ` • Size: ${formatBytes(preview.size_bytes)}` : ''}
              {preview?.total_rows !== undefined ? ` • Total Rows: ${preview.total_rows.toLocaleString()}` : ''}
              {preview?.total_columns !== undefined ? ` • Columns: ${preview.total_columns}` : ''}
            </div>
          </div>

          {/* ACTIONS */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            {copiedStatus && (
              <span
                style={{
                  background: 'var(--status-safe-bg)',
                  border: '1px solid var(--status-safe-border)',
                  color: 'var(--status-safe)',
                  padding: '4px 10px',
                  borderRadius: 'var(--radius-sm)',
                  fontSize: '11px',
                  fontWeight: 600,
                  display: 'flex',
                  alignItems: 'center',
                  gap: '4px'
                }}
              >
                <Check size={12} /> {copiedStatus}
              </span>
            )}

            {preview && preview.preview_supported && (
              <button
                className="btn btn-secondary"
                style={{ height: '30px', padding: '0 12px', fontSize: '12px' }}
                onClick={() => handleCopy()}
                title="Copy file contents to clipboard"
              >
                <Copy size={13} /> Copy
              </button>
            )}

            <a
              href={downloadUrl}
              download={filename}
              className="btn btn-primary"
              style={{ height: '30px', padding: '0 12px', fontSize: '12px', textDecoration: 'none', display: 'inline-flex', alignItems: 'center', gap: '6px' }}
            >
              <Download size={13} /> Download
            </a>

            <button
              onClick={onClose}
              style={{
                background: 'transparent',
                border: 'none',
                color: 'var(--text-muted)',
                cursor: 'pointer',
                padding: '4px',
                borderRadius: 'var(--radius-sm)'
              }}
              title="Close preview"
            >
              <X size={20} />
            </button>
          </div>
        </div>

        {/* SEARCH & CONTROLS BAR */}
        {preview && preview.preview_supported && (
          <div
            style={{
              padding: '8px 20px',
              background: 'var(--bg-app)',
              borderBottom: '1px solid var(--border-color)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: '12px'
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flex: 1, maxWidth: '400px' }}>
              <Search size={14} style={{ color: 'var(--text-muted)' }} />
              <input
                type="text"
                className="form-input"
                style={{ height: '28px', fontSize: '11px', width: '100%' }}
                placeholder={`Search inside ${filename}...`}
                value={searchTerm}
                onChange={e => setSearchTerm(e.target.value)}
              />
              {searchTerm && (
                <button
                  onClick={() => setSearchTerm('')}
                  style={{ background: 'transparent', border: 'none', cursor: 'pointer', color: 'var(--text-muted)', fontSize: '11px' }}
                >
                  Clear
                </button>
              )}
            </div>

            {/* CSV STATUS & PAGINATION */}
            {(preview.artifact_type === 'csv' || preview.artifact_type === 'parquet') && (
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', fontSize: '11px' }}>
                <span style={{ color: 'var(--text-muted)' }}>
                  Showing <strong>{preview.rows?.length || 0}</strong> of <strong>{(preview.total_rows || 0).toLocaleString()}</strong> rows
                  {preview.is_partial && (
                    <span className="badge badge-warning font-mono" style={{ marginLeft: '8px' }}>
                      Partial Preview
                    </span>
                  )}
                </span>

                <div style={{ display: 'flex', gap: '6px' }}>
                  <button
                    className="btn btn-secondary"
                    style={{ height: '24px', padding: '0 8px', fontSize: '10px' }}
                    disabled={offset === 0 || isLoading}
                    onClick={() => setOffset(Math.max(0, offset - limit))}
                  >
                    Previous {limit}
                  </button>
                  <button
                    className="btn btn-secondary"
                    style={{ height: '24px', padding: '0 8px', fontSize: '10px' }}
                    disabled={!preview.total_rows || offset + limit >= preview.total_rows || isLoading}
                    onClick={() => setOffset(offset + limit)}
                  >
                    Next {limit}
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* BODY CONTENT */}
        <div style={{ flex: 1, overflowY: 'auto', padding: '16px 20px', background: 'var(--bg-app)' }}>
          {isLoading ? (
            <div style={{ textAlign: 'center', padding: '40px 0', color: 'var(--text-muted)' }}>
              <RefreshCw className="spin" size={24} style={{ margin: '0 auto 8px', display: 'block' }} />
              Loading file preview...
            </div>
          ) : error ? (
            <div style={{ background: 'var(--status-risk-bg)', border: '1px solid var(--status-risk-border)', borderRadius: 'var(--radius-sm)', padding: '16px', color: 'var(--status-risk)' }}>
              <AlertCircle size={16} style={{ marginBottom: '4px' }} />
              <strong>Error Loading Preview:</strong> {error}
            </div>
          ) : !preview || !preview.preview_supported ? (
            <div style={{ textAlign: 'center', padding: '48px 16px', background: 'var(--bg-panel)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
              <AlertCircle size={32} style={{ color: 'var(--text-dim)', margin: '0 auto 12px' }} />
              <h4 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '4px' }}>Preview unavailable for this file type</h4>
              <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '16px' }}>
                The file <code className="font-mono">{filename}</code> cannot be rendered directly in the browser viewer.
              </p>
              <a href={downloadUrl} download={filename} className="btn btn-primary" style={{ textDecoration: 'none' }}>
                <Download size={13} /> Download Original File ({formatBytes(preview?.size_bytes || 0)})
              </a>
            </div>
          ) : preview.artifact_type === 'csv' || preview.artifact_type === 'parquet' ? (
            <div className="table-container" style={{ maxHeight: 'calc(80vh - 180px)', overflow: 'auto' }}>
              <table className="workstation-table font-mono" style={{ fontSize: '11px', width: '100%', borderCollapse: 'collapse' }}>
                <thead>
                  <tr style={{ position: 'sticky', top: 0, background: 'var(--bg-panel-header)', zIndex: 5 }}>
                    <th style={{ width: '50px', textAlign: 'center', background: 'var(--bg-panel-header)', borderBottom: '2px solid var(--border-color)' }}>#</th>
                    {preview.columns?.map(col => (
                      <th key={col} style={{ background: 'var(--bg-panel-header)', borderBottom: '2px solid var(--border-color)', padding: '8px 12px', textAlign: 'left', whiteSpace: 'nowrap' }}>
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {filteredRows.length === 0 ? (
                    <tr>
                      <td colSpan={(preview.columns?.length || 0) + 1} style={{ textAlign: 'center', padding: '24px', color: 'var(--text-muted)' }}>
                        No rows match the search query "{searchTerm}".
                      </td>
                    </tr>
                  ) : (
                    filteredRows.map((row, rIdx) => (
                      <tr key={rIdx} style={{ background: rIdx % 2 === 0 ? 'var(--bg-panel)' : 'var(--bg-app)' }}>
                        <td style={{ textAlign: 'center', color: 'var(--text-dim)', fontSize: '10px', background: 'var(--bg-panel-header)' }}>
                          {offset + rIdx + 1}
                        </td>
                        {row.map((cell, cIdx) => (
                          <td key={cIdx} style={{ padding: '6px 12px', whiteSpace: 'nowrap', borderRight: '1px solid var(--border-subtle)' }}>
                            {searchTerm && cell.toLowerCase().includes(searchTerm.toLowerCase()) ? (
                              <mark style={{ background: 'var(--status-review-border)', color: 'inherit', padding: '0 2px' }}>{cell}</mark>
                            ) : (
                              cell
                            )}
                          </td>
                        ))}
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          ) : preview.artifact_type === 'json' ? (
            <div
              style={{
                background: 'var(--bg-terminal)',
                color: 'var(--text-terminal)',
                padding: '16px',
                borderRadius: 'var(--radius-sm)',
                fontFamily: 'var(--font-mono)',
                fontSize: '12px',
                lineHeight: 1.5,
                maxHeight: 'calc(80vh - 180px)',
                overflow: 'auto',
                border: '1px solid var(--border-shell)'
              }}
            >
              {preview.parsed_json ? renderJsonTree(preview.parsed_json) : <pre style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{preview.content}</pre>}
            </div>
          ) : (
            /* Python / Code / Text / Markdown */
            <div
              style={{
                background: 'var(--bg-terminal)',
                color: 'var(--text-terminal)',
                borderRadius: 'var(--radius-sm)',
                fontFamily: 'var(--font-mono)',
                fontSize: '12px',
                lineHeight: 1.6,
                maxHeight: 'calc(80vh - 180px)',
                overflow: 'auto',
                border: '1px solid var(--border-shell)',
                display: 'flex'
              }}
            >
              <div
                style={{
                  padding: '12px 10px',
                  background: 'rgba(0,0,0,0.3)',
                  borderRight: '1px solid rgba(255,255,255,0.1)',
                  color: '#64748b',
                  userSelect: 'none',
                  textAlign: 'right',
                  fontSize: '11px'
                }}
              >
                {(preview.content || '').split('\n').map((_, idx) => (
                  <div key={idx}>{idx + 1}</div>
                ))}
              </div>
              <pre
                style={{
                  margin: 0,
                  padding: '12px 16px',
                  overflowX: 'auto',
                  whiteSpace: 'pre',
                  flex: 1
                }}
              >
                {preview.content}
              </pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
