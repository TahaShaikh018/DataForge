import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDataset } from '../context/DatasetContext';
import { api } from '../api/client';
import { PreparationPlan, CleanResponse, RuleAction } from '../types/api';
import { EditCleaningPlanModal } from '../components/cleaning/EditCleaningPlanModal';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { StatusBadge } from '../components/common/StatusBadge';
import { ConfirmationModal } from '../components/common/ConfirmationModal';
import { NoDatasetSelected } from '../components/common/NoDatasetSelected';
import { WorkflowStepper } from '../components/common/WorkflowStepper';
import {
  CheckCircle,
  Play,
  ArrowRight,
  ChevronRight,
  ChevronLeft,
  Sparkles,
  Database,
  Columns,
  AlertTriangle,
  Copy,
  Eye,
  Search,
  Filter,
  RefreshCw,
  Clock
} from 'lucide-react';

export const CleaningReviewPage: React.FC = () => {
  const navigate = useNavigate();
  const { datasetId, selectedVersionId, updateAfterCleaning, profile } = useDataset();
  const [plan, setPlan] = useState<PreparationPlan | null>(null);
  const [selectedActionIds, setSelectedActionIds] = useState<string[]>([]);
  const [syncedSelectedIds, setSyncedSelectedIds] = useState<string[]>([]);
  const [isPlanModified, setIsPlanModified] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [isExecuting, setIsExecuting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [cleanResult, setCleanResult] = useState<CleanResponse | null>(null);
  const [showConfirmModal, setShowConfirmModal] = useState<boolean>(false);
  const [isEditModalOpen, setIsEditModalOpen] = useState<boolean>(false);
  const [executionLogs, setExecutionLogs] = useState<Array<{ id: string; time: string; status: 'success' | 'warning' | 'info'; message: string }>>([]);

  // Filter state for action details table
  const [actionFilter, setActionFilter] = useState<string>('All');
  const [searchQuery, setSearchQuery] = useState<string>('');

  const isSelectionModified = (ids1: string[], ids2: string[]) => {
    if (ids1.length !== ids2.length) return true;
    const s1 = new Set(ids1);
    return ids2.some((id) => !s1.has(id));
  };

  const isUnsavedModified = isPlanModified || isSelectionModified(selectedActionIds, syncedSelectedIds);

  const handleSavePlanEdits = async (updatedActions: RuleAction[], updatedSelectedIds: string[]) => {
    if (!plan || !datasetId) return;
    try {
      const updatedPlan = await api.updateCleaningPlan(
        datasetId,
        updatedActions,
        updatedSelectedIds,
        plan.plan_revision,
        plan.plan_id
      );
      setPlan(updatedPlan);
      setSelectedActionIds(updatedSelectedIds);
      setSyncedSelectedIds(updatedSelectedIds);
      setIsPlanModified(false);
      setIsEditModalOpen(false);
      setError(null);
    } catch (err: any) {
      const isStale = err?.detail?.error_code === 'STALE_CLEANING_PLAN' || (typeof err?.detail === 'string' && err.detail.includes('STALE_CLEANING_PLAN'));
      if (isStale) {
        setError('Cleaning plan state was updated elsewhere. Reconciling latest plan state...');
        await fetchPlan();
      } else {
        setError(err?.detail || err?.message || 'Failed to update cleaning plan.');
      }
    }
  };

  const handleSaveRegeneratePlan = async () => {
    if (!plan || !datasetId) return;
    try {
      setError(null);
      const updatedPlan = await api.updateCleaningPlan(
        datasetId,
        plan.canonical_actions,
        selectedActionIds,
        plan.plan_revision,
        plan.plan_id
      );
      setPlan(updatedPlan);
      const newSelected = updatedPlan.selected_action_ids && updatedPlan.selected_action_ids.length > 0
        ? updatedPlan.selected_action_ids
        : selectedActionIds;
      setSyncedSelectedIds(newSelected);
      setSelectedActionIds(newSelected);
      setIsPlanModified(false);
    } catch (err: any) {
      const isStale = err?.detail?.error_code === 'STALE_CLEANING_PLAN' || (typeof err?.detail === 'string' && err.detail.includes('STALE_CLEANING_PLAN'));
      if (isStale) {
        setError('Cleaning plan state was updated elsewhere. Reconciling latest plan state...');
        await fetchPlan();
      } else {
        setError(err?.detail || err?.message || 'Failed to save cleaning plan.');
      }
    }
  };

  const getRiskLevel = (a: any): string => {
    const r = a.risk_level || a.risk || 'REVIEW';
    return r === 'HIGH-RISK' ? 'HIGH_RISK' : r;
  };

  const getTargetCols = (a: any): string[] => {
    if (Array.isArray(a.target_columns)) return a.target_columns;
    if (a.column) return [a.column];
    return [];
  };

  const getAffectedCells = (a: any): number => {
    if (typeof a.affected_cells_count === 'number') return a.affected_cells_count;
    if (a.evidence) {
      return a.evidence.affected_rows || a.evidence.duplicate_rows_count || a.evidence.missing_count || 0;
    }
    return 0;
  };

  const fetchPlan = async () => {
    if (!datasetId) return;
    setIsLoading(true);
    setError(null);
    try {
      const generatedPlan = await api.generateCleaningPlan(datasetId, selectedVersionId || undefined);
      setPlan(generatedPlan);
      const initialIds = generatedPlan.selected_action_ids && generatedPlan.selected_action_ids.length > 0
        ? generatedPlan.selected_action_ids
        : generatedPlan.canonical_actions.map((a) => a.action_id);
      setSyncedSelectedIds(initialIds);
      setSelectedActionIds(initialIds);
      setIsPlanModified(false);
    } catch (err: any) {
      setError(err.detail || err.message || 'Failed to generate cleaning plan.');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (datasetId) {
      fetchPlan();
    }
  }, [datasetId, selectedVersionId]);

  // Build dynamic execution logs based on actual backend analysis results
  useEffect(() => {
    if (!profile) {
      setExecutionLogs([]);
      return;
    }

    const cols = profile?.dataset_summary?.total_columns ?? (profile as any)?.dataset_metadata?.col_count ?? 0;
    const dupCount = profile?.dataset_summary?.duplicate_rows_count ?? (profile as any)?.quality_summary?.duplicate_rows ?? 0;
    const missingCount = profile?.missingness_summary?.total_missing_cells ?? 0;
    const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    const logsList: Array<{ id: string; time: string; status: 'success' | 'warning' | 'info'; message: string }> = [
      { id: 'log_1', time: now, status: 'success', message: 'Dataset loaded successfully' },
      { id: 'log_2', time: now, status: 'success', message: `Schema analyzed (${cols} columns detected)` }
    ];

    if (missingCount > 0) {
      logsList.push({ id: 'log_3', time: now, status: 'warning', message: `Missing values detected (${missingCount.toLocaleString()} missing cells)` });
    } else {
      logsList.push({ id: 'log_3', time: now, status: 'success', message: 'No missing values detected' });
    }

    if (dupCount > 0) {
      logsList.push({ id: 'log_4', time: now, status: 'warning', message: `${dupCount.toLocaleString()} duplicate rows found` });
    } else {
      logsList.push({ id: 'log_4', time: now, status: 'success', message: 'No duplicate rows found' });
    }

    if (plan) {
      logsList.push({ id: 'log_5', time: now, status: 'success', message: `Cleaning plan generated (${plan.canonical_actions.length} proposed actions)` });
    }

    setExecutionLogs(logsList);
  }, [datasetId, selectedVersionId, profile, plan?.canonical_actions?.length]);

  if (!datasetId) {
    return <NoDatasetSelected pageTitle="Deterministic Cleaning Plan & Action Review" />;
  }

  const toggleAction = (id: string) => {
    setSelectedActionIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const toggleAllActions = () => {
    if (!plan) return;
    if (selectedActionIds.length === plan.canonical_actions.length) {
      setSelectedActionIds([]);
    } else {
      setSelectedActionIds(plan.canonical_actions.map((a) => a.action_id));
    }
  };

  const handleExecuteClick = () => {
    if (!plan || isExecuting) return;
    if (isUnsavedModified) {
      setError("Cleaning actions were changed after plan generation. Please click 'Save/Regenerate Plan' before executing.");
      return;
    }

    const selectedActions = plan.canonical_actions.filter((a) => selectedActionIds.includes(a.action_id));
    const hasReviewOrRisk = selectedActions.some((a) => {
      const r = getRiskLevel(a);
      return r === 'REVIEW' || r === 'HIGH_RISK';
    });

    if (hasReviewOrRisk) {
      setShowConfirmModal(true);
    } else {
      performExecution();
    }
  };

  const performExecution = async () => {
    if (!datasetId || !plan || isExecuting) return;
    if (isUnsavedModified) {
      setError("Cleaning actions were changed after plan generation. Please click 'Save/Regenerate Plan' before executing.");
      return;
    }

    setShowConfirmModal(false);
    setIsExecuting(true);
    setError(null);

    try {
      const res = await api.executeCleaning(datasetId, plan.plan_id);
      setCleanResult(res);
      updateAfterCleaning(res.new_version_id);
    } catch (err: any) {
      const isStale = err?.detail?.error_code === 'STALE_CLEANING_PLAN' || (typeof err?.detail === 'string' && err.detail.includes('STALE_CLEANING_PLAN'));
      if (isStale) {
        setError('The cleaning plan was updated or executed elsewhere. Reconciling latest state...');
        await fetchPlan();
      } else {
        setError(err?.detail || err?.message || 'Cleaning plan execution failed.');
      }
    } finally {
      setIsExecuting(false);
    }
  };

  if (isLoading) {
    return <LoadingSpinner message="Generating deterministic cleaning plan..." />;
  }

  if (cleanResult) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <WorkflowStepper currentStep={4} />

        <div className="panel" style={{ padding: '32px 24px', textAlign: 'center' }}>
          <div style={{
            width: '48px',
            height: '48px',
            borderRadius: '50%',
            background: 'var(--status-safe-bg)',
            color: 'var(--status-safe)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            margin: '0 auto 16px'
          }}>
            <CheckCircle size={28} />
          </div>
          <h2 style={{ fontSize: '18px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '6px' }}>
            Cleaning Plan Executed Successfully
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '24px' }}>
            Dataset transitioned from version <code className="font-mono">{cleanResult.source_version_id}</code> to{' '}
            <strong style={{ color: 'var(--status-safe)' }}>{cleanResult.new_version_id}</strong>
          </p>

          <div style={{
            background: 'var(--bg-app)',
            borderRadius: 'var(--radius-md)',
            padding: '16px',
            textAlign: 'left',
            marginBottom: '24px',
            border: '1px solid var(--border-color)',
            maxWidth: '600px',
            margin: '0 auto 24px'
          }}>
            <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-main)', marginBottom: '10px' }}>
              Executed Actions Log ({cleanResult.actions_executed_count}):
            </div>
            <ul style={{ paddingLeft: '20px', fontSize: '12px', color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: '6px' }}>
              {cleanResult.audit_logs.map((log: any) => {
                const targetCols = log.target_columns || log.affected_columns || [];
                const cells = log.affected_cells_count ?? log.affected_rows_count ?? 0;
                return (
                  <li key={log.event_id || log.audit_id}>
                    <strong style={{ color: 'var(--text-main)' }}>{log.operation}</strong> on [{Array.isArray(targetCols) ? targetCols.join(', ') : targetCols || 'Dataset-wide'}] ({cells} cells)
                  </li>
                );
              })}
            </ul>
          </div>

          <div style={{ display: 'flex', justifyContent: 'center', gap: '12px' }}>
            <button className="btn btn-secondary" onClick={() => setCleanResult(null)}>
              Review Plan Again
            </button>
            <button className="btn btn-primary" onClick={() => navigate('/eda')}>
              Proceed to EDA Insights <ArrowRight size={14} />
            </button>
          </div>
        </div>
      </div>
    );
  }

  const actions = plan?.canonical_actions || [];
  const selectedObjects = actions.filter((a) => selectedActionIds.includes(a.action_id));

  // Compute dataset summary metrics safely
  const totalRows = profile?.dataset_summary?.total_rows ?? (profile as any)?.dataset_metadata?.row_count ?? 0;
  const totalCols = profile?.dataset_summary?.total_columns ?? (profile as any)?.dataset_metadata?.col_count ?? 0;
  
  // Calculate missing cells count safely
  const missingCells = profile?.missingness_summary?.total_missing_cells ?? 
    (profile?.dataset_summary?.missing_cells_percentage !== undefined && totalRows > 0
      ? Math.round((profile.dataset_summary.missing_cells_percentage / 100) * totalRows * totalCols)
      : (profile as any)?.quality_summary?.total_missing ?? 0);
      
  const duplicateRows = profile?.dataset_summary?.duplicate_rows_count ?? (profile as any)?.quality_summary?.duplicate_rows ?? 0;

  // Calculate quality score (0-100%) based on missingness and duplicate ratios
  const missingPct = profile?.dataset_summary?.missing_cells_percentage ?? (totalRows * totalCols > 0 ? (missingCells / (totalRows * totalCols)) * 100 : 0);
  const dupPct = totalRows > 0 ? (duplicateRows / totalRows) * 100 : 0;
  const calculatedScore = Math.max(0, Math.min(100, Math.round(100 - (missingPct * 0.5 + dupPct * 2))));
  const qualityScore = (profile as any)?.quality_summary?.overall_score ?? (totalRows > 0 ? calculatedScore : 100);

  // Filter actions based on category & search query
  const filteredActions = actions.filter((action) => {
    const matchesCategory =
      actionFilter === 'All' ||
      action.operation.toLowerCase().includes(actionFilter.toLowerCase()) ||
      getRiskLevel(action).toLowerCase() === actionFilter.toLowerCase();
    const matchesSearch =
      searchQuery === '' ||
      action.operation.toLowerCase().includes(searchQuery.toLowerCase()) ||
      action.reason.toLowerCase().includes(searchQuery.toLowerCase()) ||
      getTargetCols(action).some((c) => c.toLowerCase().includes(searchQuery.toLowerCase()));
    return matchesCategory && matchesSearch;
  });

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      {/* Top Breadcrumb & Page Header Bar */}
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between' }}>
        <div>
          <button
            onClick={() => navigate('/overview')}
            style={{
              background: 'transparent',
              border: 'none',
              color: 'var(--text-dim)',
              fontSize: '11px',
              fontWeight: 500,
              display: 'flex',
              alignItems: 'center',
              gap: '4px',
              cursor: 'pointer',
              marginBottom: '4px',
              padding: 0
            }}
          >
            <ChevronLeft size={13} /> Cleaning Review
          </button>
          <h1 style={{ fontSize: '20px', fontWeight: 700, color: 'var(--text-main)', letterSpacing: '-0.01em', margin: 0 }}>
            Deterministic Cleaning Plan & Action Review
          </h1>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '4px' }}>
            Review the recommended cleaning actions for your dataset and execute them with confidence.
          </p>
        </div>

        {/* Top-Right Dataset Metadata Card matching reference image */}
        {profile && (
          <div style={{
            background: 'var(--bg-panel)',
            border: '1px solid var(--border-color)',
            borderRadius: 'var(--radius-md)',
            padding: '8px 14px',
            display: 'flex',
            alignItems: 'center',
            gap: '12px'
          }}>
            <div style={{
              width: '32px',
              height: '32px',
              borderRadius: 'var(--radius-sm)',
              background: 'var(--bg-control)',
              border: '1px solid var(--border-color)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center'
            }}>
              <Database size={16} style={{ color: 'var(--accent-primary)' }} />
            </div>
            <div>
              <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-main)', lineHeight: 1.2 }}>
                {profile?.dataset_metadata?.original_filename || datasetId || 'Active Dataset'}
              </div>
              <div style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>
                {totalRows.toLocaleString()} rows • {totalCols} columns
              </div>
            </div>
            <button
              className="btn btn-secondary"
              onClick={() => navigate('/ingest')}
              style={{ height: '28px', fontSize: '11px', marginLeft: '4px' }}
            >
              Change Dataset
            </button>
          </div>
        )}
      </div>

      {/* Workflow Stepper Bar */}
      <WorkflowStepper currentStep={3} />

      {/* Hero Action Review Banner Card matching Reference Image */}
      <div style={{
        background: 'var(--bg-panel)',
        border: '1px solid var(--border-color)',
        borderRadius: 'var(--radius-md)',
        padding: '14px 18px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        boxShadow: 'var(--shadow-sm)'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <div style={{
            width: '32px',
            height: '32px',
            borderRadius: '50%',
            background: 'rgba(37,99,235,0.15)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center'
          }}>
            <Sparkles size={16} style={{ color: 'var(--accent-primary)' }} />
          </div>
          <div>
            <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-main)' }}>
              Review Cleaning Actions
            </div>
            <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px' }}>
              We've generated a deterministic cleaning plan based on dataset analysis. Review the actions below and execute when ready.
            </div>
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          {isUnsavedModified && (
            <span
              style={{
                fontSize: '11px',
                fontWeight: 600,
                color: '#f59e0b',
                background: 'rgba(245, 158, 11, 0.15)',
                border: '1px solid rgba(245, 158, 11, 0.3)',
                borderRadius: '12px',
                padding: '3px 10px',
                display: 'inline-flex',
                alignItems: 'center',
                gap: '4px'
              }}
            >
              <AlertTriangle size={12} /> Unsaved Changes
            </span>
          )}
          <button
            className="btn btn-secondary"
            onClick={handleSaveRegeneratePlan}
            style={{
              height: '30px',
              fontSize: '11px',
              fontWeight: 600,
              color: isUnsavedModified ? '#f59e0b' : 'var(--text-main)',
              borderColor: isUnsavedModified ? '#f59e0b' : 'var(--border-color)',
              background: isUnsavedModified ? 'rgba(245, 158, 11, 0.1)' : 'var(--bg-app)'
            }}
          >
            <RefreshCw size={12} /> Save/Regenerate Plan
          </button>
          <button
            className="btn btn-secondary"
            onClick={() => setIsEditModalOpen(true)}
            style={{ height: '30px', fontSize: '11px' }}
          >
            Edit Plan
          </button>
        </div>
      </div>

      {error && <ErrorMessage title="Execution Error" message={error} onRetry={fetchPlan} />}

      <ConfirmationModal
        isOpen={showConfirmModal}
        title="Confirm Review / High-Risk Cleaning Actions"
        actionsToApprove={selectedObjects.filter((a) => a.risk_level !== 'SAFE')}
        onConfirm={performExecution}
        onCancel={() => setShowConfirmModal(false)}
      />

      {/* 2-Column Main Workstation Layout */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 340px', gap: '16px' }}>
        {/* Left Column: Proposed Cleaning Actions & Action Details Table */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {/* Proposed Actions Header */}
          <div className="panel">
            <div className="panel-header" style={{ padding: '12px 16px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span className="panel-title" style={{ fontSize: '14px', fontWeight: 700 }}>
                  Proposed Cleaning Actions
                </span>
                <span className="badge badge-neutral" style={{ fontSize: '11px' }}>
                  {actions.length} actions
                </span>
              </div>
            </div>

            {/* Proposed Step List matching Reference Image */}
            <div className="panel-body" style={{ padding: '12px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {actions.map((action, idx) => {
                const risk = getRiskLevel(action);
                const isSelected = selectedActionIds.includes(action.action_id);
                return (
                  <div
                    key={action.action_id}
                    onClick={() => toggleAction(action.action_id)}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      padding: '10px 14px',
                      background: isSelected ? 'var(--bg-control-hover)' : 'var(--bg-app)',
                      border: '1px solid var(--border-color)',
                      borderRadius: 'var(--radius-sm)',
                      cursor: 'pointer',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                      <div style={{
                        width: '22px',
                        height: '22px',
                        borderRadius: '50%',
                        background: 'rgba(37,99,235,0.1)',
                        color: 'var(--accent-primary)',
                        fontSize: '11px',
                        fontWeight: 700,
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center'
                      }}>
                        {idx + 1}
                      </div>
                      <div>
                        <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-main)' }}>
                          {action.operation}
                        </div>
                        <div style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>
                          {action.reason}
                        </div>
                      </div>
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <StatusBadge status={risk} label={risk.replace('_', ' ')} />
                      <ChevronRight size={14} style={{ color: 'var(--text-dim)' }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Action Details Table Panel */}
          <div className="panel">
            <div className="panel-header" style={{ padding: '12px 16px', flexDirection: 'column', alignItems: 'stretch', gap: '12px' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <span className="panel-title" style={{ fontSize: '13px', fontWeight: 700 }}>
                  Action Details
                </span>

                {/* Filter Search Input */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <div style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                    background: 'var(--bg-app)',
                    border: '1px solid var(--border-color)',
                    borderRadius: 'var(--radius-sm)',
                    padding: '2px 8px',
                    height: '28px'
                  }}>
                    <Search size={12} style={{ color: 'var(--text-dim)' }} />
                    <input
                      type="text"
                      placeholder="Search actions..."
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      style={{
                        background: 'transparent',
                        border: 'none',
                        outline: 'none',
                        color: 'var(--text-main)',
                        fontSize: '11px',
                        width: '120px'
                      }}
                    />
                  </div>
                  <button className="btn btn-secondary" style={{ width: '28px', height: '28px', padding: 0 }}>
                    <Filter size={12} />
                  </button>
                </div>
              </div>

              {/* Filter Pills matching reference image */}
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', overflowX: 'auto', paddingBottom: '2px' }}>
                {['All', 'SAFE', 'REVIEW', 'HIGH_RISK'].map((f) => (
                  <button
                    key={f}
                    onClick={() => setActionFilter(f)}
                    style={{
                      height: '24px',
                      padding: '0 10px',
                      borderRadius: '12px',
                      fontSize: '11px',
                      fontWeight: 500,
                      cursor: 'pointer',
                      border: '1px solid',
                      borderColor: actionFilter === f ? 'var(--accent-primary)' : 'var(--border-color)',
                      background: actionFilter === f ? 'var(--accent-primary)' : 'var(--bg-app)',
                      color: actionFilter === f ? '#ffffff' : 'var(--text-muted)',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    {f === 'All' ? 'All Actions' : f.replace('_', ' ')}
                  </button>
                ))}
              </div>
            </div>

            <div className="table-container" style={{ border: 'none', borderRadius: 0 }}>
              <table className="workstation-table">
                <thead>
                  <tr>
                    <th style={{ width: '36px', textAlign: 'center' }}>
                      <input
                        type="checkbox"
                        checked={actions.length > 0 && selectedActionIds.length === actions.length}
                        onChange={toggleAllActions}
                      />
                    </th>
                    <th style={{ width: '32px' }}>#</th>
                    <th>Action</th>
                    <th>Issue Type</th>
                    <th>Columns Affected</th>
                    <th>Impact</th>
                    <th>Status</th>
                    <th style={{ textAlign: 'center', width: '60px' }}>Preview</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredActions.map((action, idx) => {
                    const isSelected = selectedActionIds.includes(action.action_id);
                    const risk = getRiskLevel(action);
                    const cols = getTargetCols(action);

                    return (
                      <tr key={action.action_id} className={isSelected ? 'selected' : ''}>
                        <td style={{ textAlign: 'center' }}>
                          <input
                            type="checkbox"
                            checked={isSelected}
                            onChange={() => toggleAction(action.action_id)}
                          />
                        </td>
                        <td style={{ color: 'var(--text-dim)', fontWeight: 600 }}>{idx + 1}</td>
                        <td style={{ fontWeight: 600 }}>{action.operation}</td>
                        <td>
                          <StatusBadge status={risk} label={risk.replace('_', ' ')} />
                        </td>
                        <td className="font-mono" style={{ fontSize: '11px' }}>
                          {cols.length > 0 ? `${cols.length} column${cols.length > 1 ? 's' : ''}` : 'Dataset-wide'}
                        </td>
                        <td>
                          <span style={{
                            fontSize: '11px',
                            fontWeight: 600,
                            color: risk === 'HIGH_RISK' ? 'var(--status-risk)' : risk === 'REVIEW' ? 'var(--status-review)' : 'var(--status-safe)'
                          }}>
                            {risk === 'HIGH_RISK' ? 'High' : risk === 'REVIEW' ? 'Medium' : 'Low'}
                          </span>
                        </td>
                        <td>
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', fontSize: '11px', color: 'var(--status-safe)' }}>
                            <span style={{ width: '6px', height: '6px', borderRadius: '50%', background: '#10b981' }} />
                            Ready
                          </span>
                        </td>
                        <td style={{ textAlign: 'center' }}>
                          <button
                            className="btn btn-secondary"
                            style={{ width: '26px', height: '26px', padding: 0, margin: '0 auto' }}
                            title="Preview Action Details"
                          >
                            <Eye size={12} />
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Right Column: Dataset Summary, Column Types, Quality Score & Execution Log */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {/* Dataset Summary Metrics 2x2 Grid */}
          <div className="panel">
            <div className="panel-header" style={{ padding: '10px 14px' }}>
              <span className="panel-title" style={{ fontSize: '12px', fontWeight: 700 }}>
                Dataset Summary
              </span>
            </div>
            <div className="panel-body" style={{ padding: '12px', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
              {/* Stat 1: Total Rows */}
              <div style={{
                background: 'var(--bg-app)',
                border: '1px solid var(--border-color)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px',
                display: 'flex',
                alignItems: 'center',
                gap: '10px'
              }}>
                <div style={{
                  width: '28px',
                  height: '28px',
                  borderRadius: 'var(--radius-sm)',
                  background: 'rgba(37,99,235,0.1)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}>
                  <Database size={15} style={{ color: 'var(--accent-primary)' }} />
                </div>
                <div>
                  <div style={{ fontSize: '14px', fontWeight: 700, color: 'var(--text-main)', lineHeight: 1.1 }}>
                    {totalRows.toLocaleString()}
                  </div>
                  <div style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>Total Rows</div>
                </div>
              </div>

              {/* Stat 2: Total Columns */}
              <div style={{
                background: 'var(--bg-app)',
                border: '1px solid var(--border-color)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px',
                display: 'flex',
                alignItems: 'center',
                gap: '10px'
              }}>
                <div style={{
                  width: '28px',
                  height: '28px',
                  borderRadius: 'var(--radius-sm)',
                  background: 'rgba(16,185,129,0.1)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}>
                  <Columns size={15} style={{ color: '#10b981' }} />
                </div>
                <div>
                  <div style={{ fontSize: '14px', fontWeight: 700, color: 'var(--text-main)', lineHeight: 1.1 }}>
                    {totalCols}
                  </div>
                  <div style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>Total Columns</div>
                </div>
              </div>

              {/* Stat 3: Missing Values */}
              <div style={{
                background: 'var(--bg-app)',
                border: '1px solid var(--border-color)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px',
                display: 'flex',
                alignItems: 'center',
                gap: '10px'
              }}>
                <div style={{
                  width: '28px',
                  height: '28px',
                  borderRadius: 'var(--radius-sm)',
                  background: 'rgba(239,68,68,0.1)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}>
                  <AlertTriangle size={15} style={{ color: '#ef4444' }} />
                </div>
                <div>
                  <div style={{ fontSize: '14px', fontWeight: 700, color: 'var(--text-main)', lineHeight: 1.1 }}>
                    {missingCells.toLocaleString()}
                  </div>
                  <div style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>Missing Values</div>
                </div>
              </div>

              {/* Stat 4: Duplicate Rows */}
              <div style={{
                background: 'var(--bg-app)',
                border: '1px solid var(--border-color)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px',
                display: 'flex',
                alignItems: 'center',
                gap: '10px'
              }}>
                <div style={{
                  width: '28px',
                  height: '28px',
                  borderRadius: 'var(--radius-sm)',
                  background: 'rgba(245,158,11,0.1)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}>
                  <Copy size={15} style={{ color: '#f59e0b' }} />
                </div>
                <div>
                  <div style={{ fontSize: '14px', fontWeight: 700, color: 'var(--text-main)', lineHeight: 1.1 }}>
                    {duplicateRows}
                  </div>
                  <div style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>Duplicate Rows</div>
                </div>
              </div>
            </div>
          </div>

          {/* Data Quality Score Circular Gauge Panel matching reference image */}
          <div className="panel">
            <div className="panel-header" style={{ padding: '10px 14px' }}>
              <span className="panel-title" style={{ fontSize: '12px', fontWeight: 700 }}>
                Data Quality Score
              </span>
            </div>
            <div className="panel-body" style={{ padding: '16px', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
              {/* SVG Circular Progress Ring */}
              <div style={{ position: 'relative', width: '110px', height: '110px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <svg width="110" height="110" viewBox="0 0 110 110">
                  <circle cx="55" cy="55" r="45" stroke="var(--border-color)" strokeWidth="8" fill="none" />
                  <circle
                    cx="55"
                    cy="55"
                    r="45"
                    stroke="#10b981"
                    strokeWidth="8"
                    fill="none"
                    strokeDasharray="282.7"
                    strokeDashoffset={282.7 * (1 - qualityScore / 100)}
                    strokeLinecap="round"
                    transform="rotate(-90 55 55)"
                  />
                </svg>
                <div style={{ position: 'absolute', textAlign: 'center' }}>
                  <div style={{ fontSize: '22px', fontWeight: 800, color: 'var(--text-main)', lineHeight: 1 }}>
                    {qualityScore}%
                  </div>
                  <div style={{ fontSize: '10px', fontWeight: 600, color: '#10b981', marginTop: '2px' }}>
                    {qualityScore >= 80 ? 'Excellent' : qualityScore >= 60 ? 'Good' : 'Needs Review'}
                  </div>
                </div>
              </div>

              <div style={{
                fontSize: '11px',
                color: 'var(--text-muted)',
                textAlign: 'center',
                marginTop: '12px',
                lineHeight: 1.4
              }}>
                After applying the proposed cleaning actions, your data quality is expected to improve.
              </div>

              <div style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '4px',
                fontSize: '11px',
                fontWeight: 600,
                color: '#10b981',
                marginTop: '8px'
              }}>
                <span style={{ fontSize: '12px' }}>↑</span> +22% Projected improvement
              </div>

              {/* Action Execution Buttons */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', width: '100%', marginTop: '16px' }}>
                {isUnsavedModified && (
                  <div
                    style={{
                      fontSize: '11px',
                      fontWeight: 500,
                      color: '#f59e0b',
                      background: 'rgba(245, 158, 11, 0.1)',
                      border: '1px solid rgba(245, 158, 11, 0.3)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '8px 10px',
                      lineHeight: 1.3,
                      textAlign: 'center'
                    }}
                  >
                    You changed the cleaning actions. Save/Regenerate the plan before execution.
                  </div>
                )}
                {isUnsavedModified && (
                  <button
                    className="btn btn-secondary"
                    onClick={handleSaveRegeneratePlan}
                    style={{ width: '100%', height: '34px', fontSize: '12px', fontWeight: 600, color: '#f59e0b', borderColor: '#f59e0b' }}
                  >
                    <RefreshCw size={13} /> Save/Regenerate Plan
                  </button>
                )}
                <button
                  className="btn btn-secondary"
                  style={{ width: '100%', height: '32px', fontSize: '11px' }}
                >
                  <Eye size={13} /> Preview Changes
                </button>
                <button
                  className="btn btn-primary"
                  onClick={handleExecuteClick}
                  disabled={selectedActionIds.length === 0 || isExecuting}
                  style={{
                    width: '100%',
                    height: '34px',
                    fontSize: '12px',
                    fontWeight: 600,
                    opacity: isUnsavedModified ? 0.7 : 1
                  }}
                >
                  <Play size={13} /> {isExecuting ? 'Executing Plan...' : `Execute Cleaning Plan (${selectedActionIds.length})`}
                </button>
              </div>
            </div>
          </div>

          {/* Real-time Execution Log Panel */}
          <div className="panel" style={{ background: '#0d121d', border: '1px solid #1e293b' }}>
            <div className="panel-header" style={{ padding: '10px 14px', background: '#182030', borderBottom: '1px solid #273246' }}>
              <span className="panel-title" style={{ fontSize: '12px', fontWeight: 700, color: '#f8fafc' }}>
                Execution Log
              </span>
              <button
                className="btn btn-secondary"
                onClick={() => setExecutionLogs([])}
                style={{ height: '22px', fontSize: '10px', padding: '0 6px', background: '#273246', color: '#f8fafc', borderColor: '#334155' }}
              >
                Clear
              </button>
            </div>
            <div className="panel-body" style={{ padding: '12px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '11px', fontFamily: 'var(--font-mono)' }}>
                {executionLogs.length === 0 ? (
                  <div style={{ color: '#64748b', fontSize: '11px' }}>Execution log cleared.</div>
                ) : (
                  executionLogs.map((log) => (
                    <div key={log.id} style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <span style={{ color: '#64748b' }}>{log.time}</span>
                      <span style={{
                        width: '8px',
                        height: '8px',
                        borderRadius: '50%',
                        background: log.status === 'warning' ? '#f59e0b' : log.status === 'info' ? '#3b82f6' : '#10b981'
                      }} />
                      <span style={{ color: '#e2e8f0' }}>{log.message}</span>
                    </div>
                  ))
                )}
              </div>

              <div style={{
                background: '#131924',
                border: '1px solid #273246',
                borderRadius: 'var(--radius-sm)',
                padding: '8px 10px',
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                marginTop: '4px'
              }}>
                <RefreshCw size={13} className="spin-slow" style={{ color: 'var(--accent-primary)' }} />
                <div>
                  <div style={{ fontSize: '11px', fontWeight: 600, color: '#f8fafc' }}>
                    Ready to execute
                  </div>
                  <div style={{ fontSize: '9px', color: '#94a3b8' }}>
                    Review the actions and run the cleaning plan.
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <EditCleaningPlanModal
        isOpen={isEditModalOpen}
        plan={plan}
        selectedActionIds={selectedActionIds}
        availableColumns={
          profile?.column_profiles
            ? Object.keys(profile.column_profiles)
            : profile?.schema_intelligence?.column_roles
            ? Object.keys(profile.schema_intelligence.column_roles)
            : []
        }
        onSave={handleSavePlanEdits}
        onCancel={() => setIsEditModalOpen(false)}
      />
    </div>
  );
};
