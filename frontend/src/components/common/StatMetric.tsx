import React from 'react';

interface StatMetricProps {
  label: string;
  value: React.ReactNode;
  sub?: string;
  badge?: React.ReactNode;
  icon?: React.ReactNode;
}

export const StatMetric: React.FC<StatMetricProps> = ({ label, value, sub, badge, icon }) => {
  return (
    <div className="metric-card">
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <span className="metric-label">{label}</span>
        {icon || badge}
      </div>
      <div className="metric-value">{value}</div>
      {sub && <div className="metric-sub">{sub}</div>}
    </div>
  );
};
