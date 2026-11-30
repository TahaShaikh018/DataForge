import React from 'react';
import { useNavigate } from 'react-router-dom';
import { HelpCircle, LayoutDashboard } from 'lucide-react';

export const NotFoundPage: React.FC = () => {
  const navigate = useNavigate();

  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        minHeight: '400px',
        padding: '32px 16px',
        width: '100%'
      }}
    >
      <div
        style={{
          background: 'var(--bg-panel)',
          border: '1px solid var(--border-color)',
          borderRadius: 'var(--radius-md)',
          padding: '40px 32px',
          maxWidth: '480px',
          width: '100%',
          textAlign: 'center',
          boxShadow: '0 8px 24px rgba(0, 0, 0, 0.4)'
        }}
      >
        <HelpCircle size={48} style={{ color: 'var(--text-dim)', margin: '0 auto 16px' }} />
        <h2 style={{ fontSize: '20px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '8px' }}>
          Page not found
        </h2>
        <p style={{ fontSize: '13px', color: 'var(--text-muted)', marginBottom: '24px' }}>
          The requested route does not exist in the Analyst Workstation.
        </p>
        <button className="btn btn-primary" onClick={() => navigate('/dashboard')}>
          <LayoutDashboard size={14} /> Back to Dashboard
        </button>
      </div>
    </div>
  );
};
