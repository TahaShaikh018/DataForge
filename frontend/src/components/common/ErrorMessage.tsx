import React from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

interface ErrorMessageProps {
  title?: string;
  message: string;
  onRetry?: () => void;
}

export const ErrorMessage: React.FC<ErrorMessageProps> = ({ title = 'Execution Warning', message, onRetry }) => {
  return (
    <div
      style={{
        background: 'var(--status-risk-bg)',
        border: '1px solid rgba(239, 68, 68, 0.4)',
        borderRadius: 'var(--radius-md)',
        padding: '16px 20px',
        marginBottom: '20px',
        display: 'flex',
        alignItems: 'flex-start',
        gap: '12px'
      }}
    >
      <AlertTriangle size={20} style={{ color: 'var(--status-risk)', marginTop: '2px', flexShrink: 0 }} />
      <div style={{ flex: 1 }}>
        <h4 style={{ fontSize: '14px', fontWeight: 600, color: 'var(--status-risk)', marginBottom: '4px' }}>{title}</h4>
        <p style={{ fontSize: '13px', color: 'var(--text-main)', lineHeight: 1.4 }}>{message}</p>
        {onRetry && (
          <button
            onClick={onRetry}
            className="btn btn-secondary"
            style={{ marginTop: '12px', fontSize: '12px', padding: '4px 10px' }}
          >
            <RefreshCw size={12} /> Retry Action
          </button>
        )}
      </div>
    </div>
  );
};
