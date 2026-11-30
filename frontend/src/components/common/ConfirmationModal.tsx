import React from 'react';
import { AlertOctagon, X } from 'lucide-react';
import { RuleAction } from '../../types/api';

interface ConfirmationModalProps {
  isOpen: boolean;
  title: string;
  actionsToApprove: RuleAction[];
  onConfirm: () => void;
  onCancel: () => void;
}

export const ConfirmationModal: React.FC<ConfirmationModalProps> = ({
  isOpen,
  title,
  actionsToApprove,
  onConfirm,
  onCancel
}) => {
  if (!isOpen) return null;

  const hasHighRisk = actionsToApprove.some((a) => a.risk_level === 'HIGH_RISK');

  return (
    <div
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        bottom: 0,
        backgroundColor: 'rgba(0, 0, 0, 0.75)',
        backdropFilter: 'blur(2px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 1000
      }}
    >
      <div
        className="panel"
        style={{
          maxWidth: '520px',
          width: '100%',
          margin: '20px',
          border: hasHighRisk ? '1px solid var(--status-risk)' : '1px solid var(--border-color)',
          boxShadow: 'var(--shadow-panel)'
        }}
      >
        <div className="panel-header" style={{ background: hasHighRisk ? 'var(--status-risk-bg)' : '#182030', borderBottom: hasHighRisk ? '1px solid var(--status-risk-border)' : '1px solid #273246' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <AlertOctagon size={18} style={{ color: hasHighRisk ? 'var(--status-risk)' : 'var(--status-review)' }} />
            <h3 style={{ fontSize: '14px', fontWeight: 700, color: hasHighRisk ? 'var(--status-risk)' : '#f8fafc' }}>{title}</h3>
          </div>
          <button onClick={onCancel} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}>
            <X size={16} />
          </button>
        </div>

        <div className="panel-body">
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '12px' }}>
            The following actions require explicit analyst authorization before execution:
          </p>

          <div style={{ maxHeight: '220px', overflowY: 'auto', marginBottom: '16px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
            {actionsToApprove.map((action) => (
              <div
                key={action.action_id}
                style={{
                  background: 'var(--bg-app)',
                  padding: '10px 12px',
                  borderRadius: 'var(--radius-sm)',
                  borderLeft: `3px solid ${action.risk_level === 'HIGH_RISK' ? 'var(--status-risk)' : 'var(--status-review)'}`
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', fontWeight: 600 }}>
                  <span>{action.operation}</span>
                  <span style={{ color: action.risk_level === 'HIGH_RISK' ? 'var(--status-risk)' : 'var(--status-review)', fontSize: '11px' }}>
                    {action.risk_level}
                  </span>
                </div>
                <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '4px' }}>
                  Columns: <code className="font-mono">{action.target_columns.join(', ') || 'Dataset-wide'}</code>
                </div>
                <div style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '2px' }}>
                  Reason: {action.reason}
                </div>
              </div>
            ))}
          </div>

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '8px' }}>
            <button onClick={onCancel} className="btn btn-secondary">
              Cancel
            </button>
            <button onClick={onConfirm} className={`btn ${hasHighRisk ? 'btn-danger' : 'btn-primary'}`}>
              Authorize & Execute
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
