import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { DatasetProvider } from './context/DatasetContext';
import { AppShell } from './components/layout/AppShell';
import { DashboardPage } from './pages/DashboardPage';
import { UploadPage } from './pages/UploadPage';
import { OverviewPage } from './pages/OverviewPage';
import { QualityPage } from './pages/QualityPage';
import { CleaningReviewPage } from './pages/CleaningReviewPage';
import { AuditTimelinePage } from './pages/AuditTimelinePage';
import { EDADashboardPage } from './pages/EDADashboardPage';
import { MLPrepPage } from './pages/MLPrepPage';
import { FinalPrepPage } from './pages/FinalPrepPage';
import { ExportCenterPage } from './pages/ExportCenterPage';
import { PrepHistoryPage } from './pages/PrepHistoryPage';
import { NotFoundPage } from './pages/NotFoundPage';
import './styles/theme.css';

import { ThemeProvider } from './context/ThemeContext';

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <ThemeProvider>
        <DatasetProvider>
          <Routes>
            <Route element={<AppShell />}>
              <Route path="/" element={<Navigate to="/dashboard" replace />} />
              <Route path="/dashboard" element={<DashboardPage />} />
              <Route path="/ingest" element={<UploadPage />} />
              <Route path="/upload" element={<Navigate to="/ingest" replace />} />
              <Route path="/overview" element={<OverviewPage />} />
              <Route path="/quality" element={<QualityPage />} />
              <Route path="/cleaning" element={<CleaningReviewPage />} />
              <Route path="/clean" element={<Navigate to="/cleaning" replace />} />
              <Route path="/eda" element={<EDADashboardPage />} />
              <Route path="/ml-preparation" element={<MLPrepPage />} />
              <Route path="/ml-prep" element={<Navigate to="/ml-preparation" replace />} />
              <Route path="/prep-gate" element={<FinalPrepPage />} />
              <Route path="/final-prep" element={<Navigate to="/prep-gate" replace />} />
              <Route path="/exports" element={<ExportCenterPage />} />
              <Route path="/export" element={<Navigate to="/exports" replace />} />
              <Route path="/audit" element={<AuditTimelinePage />} />
              <Route path="/lineage" element={<Navigate to="/audit" replace />} />
              <Route path="/history" element={<PrepHistoryPage />} />
              <Route path="*" element={<NotFoundPage />} />
            </Route>
          </Routes>
        </DatasetProvider>
      </ThemeProvider>
    </BrowserRouter>
  );
};

export default App;
