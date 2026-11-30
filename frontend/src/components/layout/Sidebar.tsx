import React from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { useDataset } from '../../context/DatasetContext';
import { ROUTES, RouteConfig } from '../../routing/routes';
import { ShieldCheck } from 'lucide-react';

export const Sidebar: React.FC = () => {
  const { datasetId } = useDataset();
  const location = useLocation();

  const sections: ('WORKSPACE' | 'ACTIVE DATASET' | 'ANALYSIS & PREP' | 'GOVERNANCE')[] = [
    'WORKSPACE',
    'ACTIVE DATASET',
    'ANALYSIS & PREP',
    'GOVERNANCE'
  ];

  return (
    <aside className="sidebar">
      <nav className="sidebar-nav">
        {sections.map((section) => {
          const sectionRoutes = ROUTES.filter((r) => r.section === section);
          if (sectionRoutes.length === 0) return null;

          return (
            <React.Fragment key={section}>
              <div className="nav-section-title">{section}</div>
              {sectionRoutes.map((route: RouteConfig) => {
                const IconComponent = route.icon;
                const isActive = location.pathname === route.path;
                const isDisabled = route.requiresDataset && !datasetId;

                return (
                  <NavLink
                    key={route.id}
                    to={route.path}
                    className={`nav-item ${isActive ? 'active' : ''} ${isDisabled ? 'dataset-disabled' : ''}`}
                    title={isDisabled ? 'Select or upload a dataset to enable' : route.label}
                  >
                    <IconComponent
                      size={15}
                      style={{
                        color: isActive ? '#38bdf8' : isDisabled ? '#475569' : '#64748b',
                        flexShrink: 0
                      }}
                    />
                    <span className="nav-item-text">{route.label}</span>
                  </NavLink>
                );
              })}
            </React.Fragment>
          );
        })}

        {!datasetId && (
          <div className="sidebar-hint-box">
            Select or upload a dataset to enable active dataset tools.
          </div>
        )}
      </nav>

      {/* System Status Footer */}
      <div className="sidebar-footer">
        <ShieldCheck size={15} style={{ color: '#10b981', flexShrink: 0 }} />
        <div style={{ display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
          <span style={{ fontSize: '11px', fontWeight: 600, color: '#f8fafc', lineHeight: 1.2 }}>
            DataForge Engine
          </span>
          <span style={{ fontSize: '10px', color: '#64748b', whiteSpace: 'nowrap' }}>
            v0.6.0 Workstation
          </span>
        </div>
      </div>
    </aside>
  );
};
