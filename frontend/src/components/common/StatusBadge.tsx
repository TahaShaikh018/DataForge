import React from 'react';

interface StatusBadgeProps {
  status: string;
  label?: string;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status, label }) => {
  const norm = (status || '').toUpperCase();
  const text = label || norm;

  let className = 'badge badge-info';
  if (['SAFE', 'PASS', 'READY', 'COMPLETED', 'SUCCESS'].includes(norm)) {
    className = 'badge badge-safe';
  } else if (['REVIEW', 'WARNING', 'READY_WITH_WARNINGS', 'MEDIUM'].includes(norm)) {
    className = 'badge badge-review';
  } else if (['HIGH_RISK', 'BLOCKED', 'FAIL', 'FAILED_VALIDATION', 'HIGH', 'CRITICAL', 'FAILED'].includes(norm)) {
    className = 'badge badge-high-risk';
  } else if (['INFO', 'LOW', 'DRAFT'].includes(norm)) {
    className = 'badge badge-info';
  }

  return <span className={className}>{text}</span>;
};
