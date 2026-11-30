import React from 'react';
import { X } from 'lucide-react';

interface ContextInspectorProps {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}

export const ContextInspector: React.FC<ContextInspectorProps> = ({ title, onClose, children }) => {
  return (
    <aside className="context-inspector">
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', borderBottom: '1px solid var(--border-color)', paddingBottom: '10px' }}>
        <h3 style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-main)' }}>{title}</h3>
        <button
          onClick={onClose}
          style={{ background: 'transparent', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}
        >
          <X size={16} />
        </button>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: '12px' }}>
        {children}
      </div>
    </aside>
  );
};
