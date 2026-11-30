import React, { createContext, useContext, useState, useEffect } from 'react';
import { api } from '../api/client';
import { ProfileResults } from '../types/api';

interface DatasetContextType {
  datasetId: string | null;
  currentVersionId: string | null;
  selectedVersionId: string | null;
  edaVersionId: string | null;
  profile: ProfileResults | null;
  availableVersions: string[];
  isLoading: boolean;
  error: string | null;
  setActiveDataset: (id: string, initialVersion?: string) => Promise<void>;
  refreshDataset: () => Promise<void>;
  switchVersion: (versionId: string) => void;
  updateAfterCleaning: (newVersionId: string) => void;
  setEDAVersion: (versionId: string) => void;
  clearDataset: () => void;
}

const DatasetContext = createContext<DatasetContextType | undefined>(undefined);

export const DatasetProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [datasetId, setDatasetIdState] = useState<string | null>(() => {
    try {
      return localStorage.getItem('dataforge_active_dataset_id') || null;
    } catch (_) {
      return null;
    }
  });
  const [currentVersionId, setCurrentVersionId] = useState<string | null>(null);
  const [selectedVersionId, setSelectedVersionId] = useState<string | null>(null);
  const [edaVersionId, setEdaVersionId] = useState<string | null>(null);
  const [profile, setProfile] = useState<ProfileResults | null>(null);
  const [availableVersions, setAvailableVersions] = useState<string[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const fetchLineageAndProfile = async (id: string) => {
    setIsLoading(true);
    setError(null);
    try {
      const prof = await api.getDatasetProfile(id);
      setProfile(prof);

      try {
        const lineage = await api.getLineage(id);
        const rawVers = lineage?.versions;
        const versionObjs = Array.isArray(rawVers) ? rawVers : (rawVers ? Object.values(rawVers) : []);
        const validVersionObjs = versionObjs.filter((v: any) => v.is_complete_dataset !== false && v.status !== 'INVALID_ARTIFACT_VERSION');
        const vers = validVersionObjs.map((v: any) => v.version_id).filter(Boolean);
        setAvailableVersions(vers.length > 0 ? vers : ['v1']);
        
        const latest = lineage.current_version_id || (vers.length > 0 ? vers[vers.length - 1] : 'v1');
        setCurrentVersionId(latest);
        setSelectedVersionId((prev) => (prev && vers.includes(prev)) ? prev : latest);
      } catch (_) {
        setAvailableVersions(['v1']);
        setCurrentVersionId('v1');
        setSelectedVersionId((prev) => prev || 'v1');
      }
    } catch (err: any) {
      // If dataset no longer exists or backend error, clear stale localStorage ID
      clearDataset();
      setError(err.detail || err.message || 'Dataset not found or no longer available.');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (datasetId) {
      fetchLineageAndProfile(datasetId);
    }
  }, [datasetId]);

  const setActiveDataset = async (id: string, initialVersion?: string) => {
    setIsLoading(true);
    setError(null);
    setDatasetIdState(id);
    try {
      localStorage.setItem('dataforge_active_dataset_id', id);
    } catch (_) {}
    if (initialVersion) {
      setSelectedVersionId(initialVersion);
    }
    await fetchLineageAndProfile(id);
  };

  const refreshDataset = async () => {
    if (datasetId) {
      await fetchLineageAndProfile(datasetId);
    }
  };

  const switchVersion = (versionId: string) => {
    setSelectedVersionId(versionId);
  };

  const updateAfterCleaning = (newVersionId: string) => {
    setCurrentVersionId(newVersionId);
    setSelectedVersionId(newVersionId);
    if (datasetId) {
      fetchLineageAndProfile(datasetId);
    }
  };

  const setEDAVersion = (versionId: string) => {
    setEdaVersionId(versionId);
  };

  const clearDataset = () => {
    try {
      localStorage.removeItem('dataforge_active_dataset_id');
    } catch (_) {}
    setDatasetIdState(null);
    setCurrentVersionId(null);
    setSelectedVersionId(null);
    setEdaVersionId(null);
    setProfile(null);
    setAvailableVersions([]);
    setError(null);
  };

  return (
    <DatasetContext.Provider
      value={{
        datasetId,
        currentVersionId,
        selectedVersionId,
        edaVersionId,
        profile,
        availableVersions,
        isLoading,
        error,
        setActiveDataset,
        refreshDataset,
        switchVersion,
        updateAfterCleaning,
        setEDAVersion,
        clearDataset
      }}
    >
      {children}
    </DatasetContext.Provider>
  );
};

export const useDataset = () => {
  const ctx = useContext(DatasetContext);
  if (!ctx) {
    throw new Error('useDataset must be used within a DatasetProvider');
  }
  return ctx;
};
