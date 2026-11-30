import React, { useState, useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDataset } from '../../context/DatasetContext';
import { Activity, ShieldCheck, Database, Bell, Search, User, ChevronDown, Sparkles, Layers, BarChart2, Cpu, Download, Clock } from 'lucide-react';

export const TopBar: React.FC = () => {
  const navigate = useNavigate();
  const { datasetId, profile } = useDataset();
  const [searchQuery, setSearchQuery] = useState('');
  const [isSearchFocused, setIsSearchFocused] = useState(false);
  const searchRef = useRef<HTMLDivElement>(null);

  // Close search dropdown on click outside
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (searchRef.current && !searchRef.current.contains(event.target as Node)) {
        setIsSearchFocused(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // Keyboard shortcut Ctrl+K focus
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
        e.preventDefault();
        setIsSearchFocused(true);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const searchItems = [
    { label: 'Analyst Dashboard', path: '/dashboard', category: 'Workspace', icon: Activity },
    { label: 'Ingest Dataset File', path: '/ingest', category: 'Workspace', icon: Database },
    { label: 'Dataset Overview & Schema', path: '/overview', category: 'Active Dataset', icon: Layers },
    { label: 'Data Quality Control Center', path: '/quality', category: 'Active Dataset', icon: ShieldCheck },
    { label: 'Deterministic Cleaning Review', path: '/cleaning', category: 'Active Dataset', icon: Sparkles },
    { label: 'EDA Insights & Visualizations', path: '/eda', category: 'Analysis', icon: BarChart2 },
    { label: 'ML Preparation & Leakage Gate', path: '/ml-preparation', category: 'Preparation', icon: Cpu },
    { label: 'Final Prep Gate', path: '/prep-gate', category: 'Preparation', icon: ShieldCheck },
    { label: 'Artifact Export Center', path: '/exports', category: 'Exports', icon: Download },
    { label: 'Lineage & Audit History', path: '/audit', category: 'Governance', icon: Clock },
  ];

  const filteredSearch = searchItems.filter(
    (item) =>
      item.label.toLowerCase().includes(searchQuery.toLowerCase()) ||
      item.category.toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <header className="top-bar" style={{
      height: '52px',
      background: '#0d121d',
      borderBottom: '1px solid #1e293b',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      padding: '0 16px',
      zIndex: 100,
      flexShrink: 0
    }}>
      <div className="top-bar-left" style={{ display: 'flex', alignItems: 'center', gap: '20px' }}>
        <div
          onClick={() => navigate('/dashboard')}
          style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: 'pointer' }}
        >
          <div style={{
            width: '28px',
            height: '28px',
            borderRadius: '6px',
            background: 'linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 2px 4px rgba(37,99,235,0.4)'
          }}>
            <Activity size={16} style={{ color: '#ffffff' }} />
          </div>
          <div>
            <div style={{ fontSize: '14px', fontWeight: 700, color: '#f8fafc', lineHeight: 1.1 }}>
              DataForge
            </div>
            <div style={{ fontSize: '9px', color: '#64748b', fontWeight: 500 }}>
              Clean Data. Smarter Decisions.
            </div>
          </div>
        </div>

        {/* Working Global Workstation Search */}
        <div ref={searchRef} style={{ position: 'relative' }}>
          <div style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            background: '#182030',
            border: isSearchFocused ? '1px solid #2563eb' : '1px solid #273246',
            borderRadius: '6px',
            padding: '4px 10px',
            width: '320px',
            height: '32px',
            transition: 'all 0.15s ease'
          }}>
            <Search size={14} style={{ color: '#64748b' }} />
            <input
              type="text"
              placeholder="Search datasets, actions, or insights..."
              value={searchQuery}
              onFocus={() => setIsSearchFocused(true)}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{
                background: 'transparent',
                border: 'none',
                outline: 'none',
                color: '#f8fafc',
                fontSize: '12px',
                width: '100%'
              }}
            />
          </div>

          {/* Interactive Search Results Dropdown */}
          {isSearchFocused && (
            <div style={{
              position: 'absolute',
              top: '38px',
              left: 0,
              width: '360px',
              background: '#131924',
              border: '1px solid #273246',
              borderRadius: '6px',
              boxShadow: '0 10px 25px rgba(0,0,0,0.5)',
              maxHeight: '320px',
              overflowY: 'auto',
              padding: '6px 0',
              zIndex: 200
            }}>
              <div style={{ padding: '6px 12px', fontSize: '10px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase' }}>
                Quick Navigation & Workstation Tools
              </div>
              {filteredSearch.length === 0 ? (
                <div style={{ padding: '12px', fontSize: '11px', color: '#94a3b8', textAlign: 'center' }}>
                  No matching tools found for "{searchQuery}"
                </div>
              ) : (
                filteredSearch.map((item) => {
                  const Icon = item.icon;
                  return (
                    <div
                      key={item.path}
                      onClick={() => {
                        navigate(item.path);
                        setIsSearchFocused(false);
                      }}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        padding: '8px 12px',
                        cursor: 'pointer',
                        transition: 'background 0.12s ease'
                      }}
                      onMouseEnter={(e) => (e.currentTarget.style.background = '#1a2232')}
                      onMouseLeave={(e) => (e.currentTarget.style.background = 'transparent')}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                        <Icon size={14} style={{ color: '#38bdf8' }} />
                        <span style={{ fontSize: '12px', fontWeight: 500, color: '#f8fafc' }}>{item.label}</span>
                      </div>
                      <span style={{ fontSize: '10px', color: '#64748b', background: '#0d121d', padding: '2px 6px', borderRadius: '3px' }}>
                        {item.category}
                      </span>
                    </div>
                  );
                })
              )}
            </div>
          )}
        </div>
      </div>

      <div className="top-bar-right" style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
        {/* Active Dataset Display without Version Selectors */}
        {datasetId && profile ? (
          <div style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            background: '#182030',
            border: '1px solid #273246',
            borderRadius: '6px',
            padding: '4px 12px',
            height: '32px'
          }}>
            <Database size={13} style={{ color: '#2563eb' }} />
            <span style={{ fontSize: '12px', fontWeight: 600, color: '#f8fafc', maxWidth: '180px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {profile.dataset_metadata?.original_filename || datasetId}
            </span>
          </div>
        ) : (
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <ShieldCheck size={14} style={{ color: '#10b981' }} />
            <span style={{ fontSize: '11px', color: '#94a3b8' }}>
              Deterministic Gate: <strong style={{ color: '#10b981' }}>ACTIVE</strong>
            </span>
          </div>
        )}

        {/* Notification Icon */}
        <button
          title="Notifications"
          style={{
            width: '32px',
            height: '32px',
            borderRadius: '50%',
            background: '#182030',
            border: '1px solid #273246',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: '#94a3b8',
            cursor: 'pointer',
            position: 'relative'
          }}
        >
          <Bell size={15} />
          <span style={{
            position: 'absolute',
            top: '6px',
            right: '6px',
            width: '6px',
            height: '6px',
            borderRadius: '50%',
            background: '#ef4444'
          }} />
        </button>

        {/* User Profile Pill */}
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '8px',
          padding: '2px 8px 2px 4px',
          background: '#182030',
          border: '1px solid #273246',
          borderRadius: '20px',
          height: '32px',
          cursor: 'pointer'
        }}>
          <div style={{
            width: '24px',
            height: '24px',
            borderRadius: '50%',
            background: 'linear-gradient(135deg, #6366f1 0%, #4f46e5 100%)',
            color: '#ffffff',
            fontSize: '10px',
            fontWeight: 700,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center'
          }}>
            TS
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', textAlign: 'left', lineHeight: 1.1 }}>
            <span style={{ fontSize: '11px', fontWeight: 600, color: '#f8fafc' }}>Taha Shaikh</span>
            <span style={{ fontSize: '9px', color: '#64748b' }}>Workspace</span>
          </div>
          <ChevronDown size={12} style={{ color: '#64748b' }} />
        </div>
      </div>
    </header>
  );
};
