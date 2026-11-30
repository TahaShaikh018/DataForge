import React from 'react';
import { useDataset } from '../../context/DatasetContext';
import {
  Activity,
  Upload,
  Database,
  ShieldCheck,
  Wrench,
  GitBranch,
  BarChart2,
  Cpu,
  CheckCircle2,
  Download,
  History,
  LayoutDashboard
} from 'lucide-react';

interface HeaderProps {
  currentTab: string;
  onTabChange: (tab: string) => void;
}

export const Header: React.FC<HeaderProps> = ({ currentTab, onTabChange }) => {
  const { datasetId, currentVersionId, selectedVersionId, availableVersions, switchVersion, profile } = useDataset();

  return (
    <header className="app-header">
      <div className="brand-section">
        <Activity size={22} style={{ color: '#60a5fa' }} />
        <span className="brand-title">DataForge</span>
        <span className="badge badge-info" style={{ fontSize: '10px' }}>v0.6.0</span>

        {datasetId && profile && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginLeft: '16px', borderLeft: '1px solid var(--border-color)', paddingLeft: '16px' }}>
            <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-main)' }}>
              {profile.dataset_metadata.original_filename}
            </span>
            <span style={{ fontSize: '11px', color: 'var(--text-dim)' }}>({datasetId})</span>

            {availableVersions.length > 0 && (
              <select
                className="form-select"
                style={{ padding: '2px 8px', fontSize: '11px', width: 'auto' }}
                value={selectedVersionId || currentVersionId || 'v1'}
                onChange={(e) => switchVersion(e.target.value)}
              >
                {availableVersions.map((v) => (
                  <option key={v} value={v}>
                    Version {v} {v === currentVersionId ? '(Active)' : ''}
                  </option>
                ))}
              </select>
            )}
          </div>
        )}
      </div>

      <nav className="nav-links">
        <button className={`nav-item ${currentTab === 'dashboard' ? 'active' : ''}`} onClick={() => onTabChange('dashboard')}>
          <LayoutDashboard size={14} /> Dashboard
        </button>
        <button className={`nav-item ${currentTab === 'upload' ? 'active' : ''}`} onClick={() => onTabChange('upload')}>
          <Upload size={14} /> Upload
        </button>
        {datasetId && (
          <>
            <button className={`nav-item ${currentTab === 'overview' ? 'active' : ''}`} onClick={() => onTabChange('overview')}>
              <Database size={14} /> Overview
            </button>
            <button className={`nav-item ${currentTab === 'quality' ? 'active' : ''}`} onClick={() => onTabChange('quality')}>
              <ShieldCheck size={14} /> Quality
            </button>
            <button className={`nav-item ${currentTab === 'clean' ? 'active' : ''}`} onClick={() => onTabChange('clean')}>
              <Wrench size={14} /> Cleaning
            </button>
            <button className={`nav-item ${currentTab === 'lineage' ? 'active' : ''}`} onClick={() => onTabChange('lineage')}>
              <GitBranch size={14} /> Lineage
            </button>
            <button className={`nav-item ${currentTab === 'eda' ? 'active' : ''}`} onClick={() => onTabChange('eda')}>
              <BarChart2 size={14} /> EDA
            </button>
            <button className={`nav-item ${currentTab === 'ml-prep' ? 'active' : ''}`} onClick={() => onTabChange('ml-prep')}>
              <Cpu size={14} /> ML Prep
            </button>
            <button className={`nav-item ${currentTab === 'final-prep' ? 'active' : ''}`} onClick={() => onTabChange('final-prep')}>
              <CheckCircle2 size={14} /> Prep Gate
            </button>
            <button className={`nav-item ${currentTab === 'export' ? 'active' : ''}`} onClick={() => onTabChange('export')}>
              <Download size={14} /> Export
            </button>
            <button className={`nav-item ${currentTab === 'history' ? 'active' : ''}`} onClick={() => onTabChange('history')}>
              <History size={14} /> History
            </button>
          </>
        )}
      </nav>
    </header>
  );
};
