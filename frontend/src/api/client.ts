import {
  DatasetSummaryItem,
  ProfileResults,
  PreviewResponse,
  PreparationPlan,
  CleanResponse,
  AuditLogEntry,
  LineageTree,
  EDAReport,
  EDAFinding,
  RuleAction,
  LeakageReport,
  MLPrepRequest,
  MLPrepResponse,
  PreparationConfig,
  ValidationReport,
  PreparationRecord,
  ArtifactPackageResponse,
  ArtifactPreviewResponse
} from '../types/api';

const API_BASE = '/api';

export interface UploadProgressEvent {
  status: 'UPLOAD_STARTED' | 'UPLOADING' | 'UPLOAD_COMPLETE' | 'UPLOAD_FAILED';
  progressPct: number;
  loadedBytes: number;
  totalBytes: number;
  error?: string;
  data?: ProfileResults;
}

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(`API Error (${status}): ${detail}`);
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(endpoint: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${endpoint}`, {
      headers: {
        'Content-Type': 'application/json',
        ...options?.headers
      },
      ...options
    });
  } catch (err: any) {
    throw new ApiError(0, `Network failure: ${err.message || 'Backend service unreachable'}`);
  }

  const text = await response.text();
  let data: any;
  try {
    data = text ? JSON.parse(text) : {};
  } catch (_) {
    if (!response.ok) {
      throw new ApiError(response.status, `Server returned HTTP ${response.status} (${response.statusText}). Make sure backend server is running.`);
    }
    throw new ApiError(response.status, `Server returned invalid JSON response: ${text.slice(0, 120)}`);
  }

  if (!response.ok) {
    const errorDetail = data?.detail ? (typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)) : response.statusText;
    throw new ApiError(response.status, errorDetail);
  }

  return data as T;
}

export const api = {
  // Datasets & Ingestion
  listDatasets: (): Promise<DatasetSummaryItem[]> => request<DatasetSummaryItem[]>('/datasets'),

  getDatasetProfile: (id: string): Promise<ProfileResults> => request<ProfileResults>(`/datasets/${id}`),

  getDatasetPreview: (id: string, limit: number = 10): Promise<PreviewResponse> =>
    request<PreviewResponse>(`/datasets/${id}/preview?limit=${limit}`),

  uploadDataset: (
    file: File,
    onProgress?: (evt: UploadProgressEvent) => void
  ): Promise<ProfileResults> => {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const formData = new FormData();
      formData.append('file', file);

      if (onProgress) {
        onProgress({
          status: 'UPLOAD_STARTED',
          progressPct: 0,
          loadedBytes: 0,
          totalBytes: file.size
        });
      }

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && onProgress) {
          const pct = Math.round((event.loaded / event.total) * 100);
          onProgress({
            status: 'UPLOADING',
            progressPct: pct,
            loadedBytes: event.loaded,
            totalBytes: event.total
          });
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const data: ProfileResults = JSON.parse(xhr.responseText);
            if (onProgress) {
              onProgress({
                status: 'UPLOAD_COMPLETE',
                progressPct: 100,
                loadedBytes: file.size,
                totalBytes: file.size,
                data
              });
            }
            resolve(data);
          } catch (err) {
            const errorMsg = 'Failed to parse upload server response.';
            if (onProgress) onProgress({ status: 'UPLOAD_FAILED', progressPct: 0, loadedBytes: 0, totalBytes: file.size, error: errorMsg });
            reject(new ApiError(xhr.status, errorMsg));
          }
        } else {
          let errorMsg = xhr.statusText;
          try {
            const errObj = JSON.parse(xhr.responseText);
            if (errObj.detail) errorMsg = typeof errObj.detail === 'string' ? errObj.detail : JSON.stringify(errObj.detail);
          } catch (_) {}
          if (onProgress) onProgress({ status: 'UPLOAD_FAILED', progressPct: 0, loadedBytes: 0, totalBytes: file.size, error: errorMsg });
          reject(new ApiError(xhr.status, errorMsg));
        }
      };

      xhr.onerror = () => {
        const errorMsg = 'Network connection error during file upload.';
        if (onProgress) onProgress({ status: 'UPLOAD_FAILED', progressPct: 0, loadedBytes: 0, totalBytes: file.size, error: errorMsg });
        reject(new ApiError(0, errorMsg));
      };

      xhr.open('POST', `${API_BASE}/upload`);
      xhr.send(formData);
    });
  },

  // Cleaning & Quality
  generateCleaningPlan: (id: string, versionId?: string): Promise<PreparationPlan> => {
    const query = versionId ? `?version_id=${encodeURIComponent(versionId)}` : '';
    return request<PreparationPlan>(`/datasets/${id}/plan${query}`, { method: 'POST' });
  },

  updateCleaningPlan: (
    id: string,
    actions?: RuleAction[],
    selectedActionIds?: string[],
    submittedPlanRevision?: number,
    planId?: string
  ): Promise<PreparationPlan> => {
    return request<PreparationPlan>(`/datasets/${id}/plan/update`, {
      method: 'POST',
      body: JSON.stringify({
        dataset_id: id,
        plan_id: planId,
        canonical_actions: actions,
        selected_action_ids: selectedActionIds,
        submitted_plan_revision: submittedPlanRevision
      })
    });
  },

  executeCleaning: (
    id: string,
    planOrId?: string | PreparationPlan,
    approvedActionIds?: string[],
    submittedPlanRevision?: number
  ): Promise<CleanResponse> => {
    const payload: any = { dataset_id: id };
    if (typeof planOrId === 'string') {
      payload.plan_id = planOrId;
    } else if (planOrId && typeof planOrId === 'object') {
      payload.plan_id = planOrId.plan_id;
      payload.approved_plan = planOrId;
    }
    if (approvedActionIds) {
      payload.approved_action_ids = approvedActionIds;
    }
    if (submittedPlanRevision !== undefined) {
      payload.submitted_plan_revision = submittedPlanRevision;
    }
    return request<CleanResponse>(`/datasets/${id}/clean`, {
      method: 'POST',
      body: JSON.stringify(payload)
    });
  },

  getAuditLog: (id: string): Promise<{ dataset_id: string; audit_logs: AuditLogEntry[] }> =>
    request<{ dataset_id: string; audit_logs: AuditLogEntry[] }>(`/datasets/${id}/audit-log`),

  getLineage: (id: string): Promise<LineageTree> => request<LineageTree>(`/datasets/${id}/lineage`),

  // EDA & Insights
  runEDA: (id: string, targetColumn?: string, versionId?: string): Promise<EDAReport> => {
    return request<EDAReport>(`/datasets/${id}/eda/analyze`, {
      method: 'POST',
      body: JSON.stringify({ target_column: targetColumn, version_id: versionId })
    });
  },

  getEDAReport: (id: string): Promise<EDAReport> => request<EDAReport>(`/datasets/${id}/eda/report`),

  getEDAVisualizations: (id: string): Promise<{ dataset_id: string; visualizations: Record<string, any> }> =>
    request<{ dataset_id: string; visualizations: Record<string, any> }>(`/datasets/${id}/eda/visualizations`),

  getEDAFindings: (id: string, severity?: string): Promise<{ dataset_id: string; total_findings: number; findings: EDAFinding[] }> => {
    const q = severity ? `?severity=${severity}` : '';
    return request<{ dataset_id: string; total_findings: number; findings: EDAFinding[] }>(`/datasets/${id}/eda/findings${q}`);
  },

  getEDASummary: (id: string): Promise<Record<string, any>> => request<Record<string, any>>(`/datasets/${id}/eda/summary`),

  // ML Prep & Transformation
  scanLeakage: (id: string, targetColumn: string, versionId?: string): Promise<LeakageReport> => {
    const q = versionId ? `&version_id=${encodeURIComponent(versionId)}` : '';
    return request<LeakageReport>(`/datasets/${id}/ml/leakage-check?target_column=${encodeURIComponent(targetColumn)}${q}`, { method: 'POST' });
  },

  prepareML: (id: string, config: MLPrepRequest, versionId?: string): Promise<MLPrepResponse> => {
    const q = versionId ? `?version_id=${encodeURIComponent(versionId)}` : '';
    return request<MLPrepResponse>(`/datasets/${id}/ml/prep${q}`, {
      method: 'POST',
      body: JSON.stringify(config)
    });
  },

  getMLPipeline: (id: string): Promise<Record<string, any>> => request<Record<string, any>>(`/datasets/${id}/ml/pipeline`),

  // Final Dataset Preparation
  generatePrepPlan: (id: string, config: PreparationConfig): Promise<Record<string, any>> => {
    return request<Record<string, any>>(`/datasets/${id}/prepare/plan`, {
      method: 'POST',
      body: JSON.stringify(config)
    });
  },

  executePrep: (id: string, planId: string): Promise<Record<string, any>> => {
    return request<Record<string, any>>(`/datasets/${id}/prepare/execute`, {
      method: 'POST',
      body: JSON.stringify({ plan_id: planId })
    });
  },

  listPreparations: (id: string): Promise<{ dataset_id: string; preparations: PreparationRecord[] }> =>
    request<{ dataset_id: string; preparations: PreparationRecord[] }>(`/datasets/${id}/preparations`),

  getDatasetPreparations: (id: string): Promise<{ dataset_id: string; preparations: PreparationRecord[] }> =>
    request<{ dataset_id: string; preparations: PreparationRecord[] }>(`/datasets/${id}/preparations`),

  getPrepManifest: (id: string, prepId: string): Promise<Record<string, any>> =>
    request<Record<string, any>>(`/datasets/${id}/preparations/${prepId}/manifest`),

  getPrepValidation: (id: string, prepId: string): Promise<ValidationReport> =>
    request<ValidationReport>(`/datasets/${id}/preparations/${prepId}/validation`),

  getPrepArtifacts: (id: string, prepId: string): Promise<ArtifactPackageResponse> =>
    request<ArtifactPackageResponse>(`/datasets/${id}/preparations/${prepId}/artifacts`),

  previewPrepArtifact: (id: string, prepId: string, filename: string, offset: number = 0, limit: number = 100): Promise<ArtifactPreviewResponse> =>
    request<ArtifactPreviewResponse>(`/datasets/${id}/preparations/${prepId}/preview/${encodeURIComponent(filename)}?offset=${offset}&limit=${limit}`),

  getArtifactDownloadUrl: (id: string, prepId: string, filename: string): string =>
    `${API_BASE}/datasets/${id}/preparations/${prepId}/download/${encodeURIComponent(filename)}`
};
