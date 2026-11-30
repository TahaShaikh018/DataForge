import React from 'react';

interface WorkstationPanelProps {
  title?: React.ReactNode;
  actions?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  style?: React.CSSProperties;
}

export const WorkstationPanel: React.FC<WorkstationPanelProps> = ({ title, actions, children, className = '', style }) => {
  return (
    <div className={`panel ${className}`} style={style}>
      {title && (
        <div className="panel-header">
          <div className="panel-title">{title}</div>
          {actions && <div>{actions}</div>}
        </div>
      )}
      <div className="panel-body">{children}</div>
    </div>
  );
};
