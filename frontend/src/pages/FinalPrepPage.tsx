import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDataset } from '../context/DatasetContext';
import { api } from '../api/client';
import { PreparationConfig, ValidationReport } from '../types/api';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { StatusBadge } from '../components/common/StatusBadge';
import { PageHeader } from '../components/common/PageHeader';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { NoDatasetSelected } from '../components/common/NoDatasetSelected';
import { ArtifactList } from '../components/artifacts/ArtifactList';
import { CheckCircle2, Play, ArrowRight, ShieldCheck, FileCheck, Layers, AlertTriangle, RefreshCw } from 'lucide-react';
import { getProfileColumns } from '../utils/schemaUtils';

export const FinalPrepPage: React.FC = () => {
  const navigate = useNavigate();
  const { datasetId, selectedVersionId, profile, updateAfterCleaning } = useDataset();

  const [mode, setMode] = useState<'ANALYTICS_READY' | 'ML_TRAINING' | 'ML_TESTING' | 'ML_INFERENCE'>('ML_TRAINING');
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [outputFormat, setOutputFormat] = useState<'csv' | 'parquet'>('csv');

  const [planModel, setPlanModel] = useState<any | null>(null);
  const [prepResult, setPrepResult] = useState<any | null>(null);
  const [valReport, setValReport] = useState<ValidationReport | null>(null);

  const [step, setStep] = useState<'CONFIG' | 'REVIEW' | 'DONE'>('CONFIG');
  const [isGeneratingPlan, setIsGeneratingPlan] = useState<boolean>(false);
  const [isExecuting, setIsExecuting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  if (!datasetId) {
    return <NoDatasetSelected pageTitle="Final Dataset Preparation & Packaging Gate" />;
  }

  const allColumns = getProfileColumns(profile);

  const handleGeneratePlan = async () => {
    if (!datasetId) return;
    setIsGeneratingPlan(true);
    setError(null);

    const config: PreparationConfig = {
      source_dataset_id: datasetId,
      source_version_id: selectedVersionId || undefined,
      preparation_mode: mode,
      target_column: mode !== 'ANALYTICS_READY' ? targetColumn || undefined : undefined,
      output_format: outputFormat
    };

    try {
      const generated = await api.generatePrepPlan(datasetId, config);
      setPlanModel(generated);
      setStep('REVIEW');
    } catch (err: any) {
      setError(err.detail || err.message || 'Preparation plan generation failed.');
    } finally {
      setIsGeneratingPlan(false);
    }
  };

  const handleExecutePreparation = async () => {
    if (!datasetId || !planModel) return;
    setIsExecuting(true);
    setError(null);

    try {
      const res = await api.executePrep(datasetId, planModel.plan_id);
      setPrepResult(res);
      setValReport(res.validation_report || res);
      if (res.new_version_id) {
        updateAfterCleaning(res.new_version_id);
      }
      setStep('DONE');
    } catch (err: any) {
      setError(err.detail || err.message || 'Preparation plan execution failed.');
    } finally {
      setIsExecuting(false);
    }
  };

  const handleSwitchToTraining = () => {
    setMode('ML_TRAINING');
    setPlanModel(null);
    setPrepResult(null);
    setValReport(null);
    setError(null);
    setStep('CONFIG');
  };

  const isFailed = valReport?.is_valid === false || prepResult?.is_valid === false || valReport?.status === 'FAILED_VALIDATION' || valReport?.status === 'BLOCKED';
  const failureReasons: string[] = valReport?.failure_reasons || prepResult?.failure_reasons || [];
  const checksFailed: string[] = valReport?.checks_failed || [];
  const checksPassed: string[] = valReport?.checks_passed || [];

  return (
    <div>
      <PageHeader
        title="Final Dataset Preparation & Packaging Gate"
        description={`Phase 5 readiness validation gate for version ${selectedVersionId || 'v1'}`}
      />

      <div className="step-wizard">
        <div className={`step-item ${step === 'CONFIG' ? 'active' : 'completed'}`}>
          <div className="step-number">1</div>
          <span>Plan & Config</span>
        </div>
        <div className="step-divider" />
        <div className={`step-item ${step === 'REVIEW' ? 'active' : step === 'DONE' ? 'completed' : ''}`}>
          <div className="step-number">2</div>
          <span>Review & Approve</span>
        </div>
        <div className="step-divider" />
        <div className={`step-item ${step === 'DONE' ? 'active completed' : ''}`}>
          <div className="step-number">3</div>
          <span>Validate & Export</span>
        </div>
      </div>

      {error && <ErrorMessage title="Preparation Gate Error" message={error} />}

      {step === 'CONFIG' && (
        <WorkstationPanel
          title={
            <>
              <Layers size={15} /> Configure Dataset Preparation Mode
            </>
          }
          style={{ maxWidth: '640px', margin: '0 auto' }}
        >
          <div className="form-group" style={{ marginBottom: '12px' }}>
            <label className="form-label">Preparation Mode</label>
            <select className="form-select" value={mode} onChange={(e) => setMode(e.target.value as any)}>
              <option value="ML_TRAINING">ML_TRAINING (Fit Pipeline + Split Train/Val/Test)</option>
              <option value="ANALYTICS_READY">ANALYTICS_READY (Cleaned Unified Table)</option>
              <option value="ML_TESTING">ML_TESTING (Transform Holdout Test Data)</option>
              <option value="ML_INFERENCE">ML_INFERENCE (Transform Unlabeled Production Batch)</option>
            </select>
          </div>

          {mode === 'ML_TESTING' && (
            <div style={{ background: 'var(--bg-app)', padding: '10px 12px', borderRadius: 'var(--radius-sm)', fontSize: '11px', color: 'var(--text-muted)', marginBottom: '12px', border: '1px solid var(--border-color)', lineHeight: 1.4 }}>
              💡 <strong>ML_TESTING Requirement:</strong> Applies an already-fitted <code>ML_TRAINING</code> preprocessing pipeline without refitting. Ensure you have run <code>ML_TRAINING</code> first for this dataset to fit and save the pipeline artifact.
            </div>
          )}

          {mode !== 'ANALYTICS_READY' && (
            <div className="form-group" style={{ marginBottom: '12px' }}>
              <label className="form-label">Target Column</label>
              <select className="form-select" value={targetColumn} onChange={(e) => setTargetColumn(e.target.value)}>
                <option value="">-- Select Target Column --</option>
                {allColumns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="form-group" style={{ marginBottom: '16px' }}>
            <label className="form-label">Output Artifact Format</label>
            <select className="form-select" value={outputFormat} onChange={(e) => setOutputFormat(e.target.value as any)}>
              <option value="csv">CSV (.csv)</option>
              <option value="parquet">Parquet (.parquet)</option>
            </select>
          </div>

          <button className="btn btn-primary" style={{ width: '100%' }} onClick={handleGeneratePlan} disabled={isGeneratingPlan}>
            <Play size={13} /> {isGeneratingPlan ? 'Generating Plan...' : 'Generate Preparation Plan'}
          </button>
        </WorkstationPanel>
      )}

      {step === 'REVIEW' && planModel && (
        <WorkstationPanel
          title={
            <>
              <ShieldCheck size={15} /> Review & Authorize Preparation Plan
            </>
          }
          style={{ maxWidth: '640px', margin: '0 auto' }}
        >
          <div style={{ background: 'var(--bg-app)', padding: '12px', borderRadius: 'var(--radius-sm)', fontSize: '12px', marginBottom: '16px', border: '1px solid var(--border-color)' }}>
            <div>Plan ID: <code className="font-mono" style={{ color: 'var(--accent-primary)' }}>{planModel.plan_id}</code></div>
            <div style={{ marginTop: '2px' }}>SHA-256 Plan Hash: <code className="font-mono" style={{ fontSize: '10px' }}>{planModel.plan_hash}</code></div>
            <div style={{ marginTop: '4px', display: 'flex', alignItems: 'center', gap: '6px' }}>
              Approval Status: <StatusBadge status={planModel.approval_status} />
            </div>
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <button className="btn btn-secondary" onClick={() => setStep('CONFIG')}>
              Back to Config
            </button>
            <button className="btn btn-primary" onClick={handleExecutePreparation} disabled={isExecuting}>
              <CheckCircle2 size={13} /> {isExecuting ? 'Executing & Packaging...' : 'Authorize & Execute Preparation'}
            </button>
          </div>
        </WorkstationPanel>
      )}

      {step === 'DONE' && prepResult && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <WorkstationPanel>
            <div style={{ textAlign: 'center', padding: '16px' }}>
              <FileCheck size={36} style={{ color: !isFailed ? 'var(--status-safe)' : 'var(--status-risk)', margin: '0 auto 8px' }} />
              <h2 style={{ fontSize: '16px', fontWeight: 700, marginBottom: '4px' }}>
                Final Readiness Gate Status: {valReport?.status || prepResult.validation_status || prepResult.status || 'READY'}
              </h2>
              <p style={{ color: 'var(--text-muted)', fontSize: '12px' }}>
                Preparation ID: <code className="font-mono" style={{ color: 'var(--accent-primary)' }}>{prepResult.preparation_id}</code> | Mode: {prepResult.preparation_mode || mode}
              </p>
            </div>
          </WorkstationPanel>

          {isFailed && (
            <WorkstationPanel title="Validation Gate Failure Diagnostics">
              <div style={{ background: 'rgba(239, 68, 68, 0.08)', border: '1px solid var(--status-risk)', borderRadius: 'var(--radius-sm)', padding: '14px', marginBottom: '8px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px', color: 'var(--status-risk)', fontWeight: 700, fontSize: '13px' }}>
                  <AlertTriangle size={16} /> Preparation Validation Gate Failed
                </div>

                {failureReasons.length > 0 && (
                  <div style={{ marginBottom: '10px' }}>
                    <div style={{ fontWeight: 600, fontSize: '12px', marginBottom: '4px' }}>Failure Reasons:</div>
                    <ul style={{ margin: 0, paddingLeft: '20px', fontSize: '12px', color: 'var(--text-main)', lineHeight: 1.5 }}>
                      {failureReasons.map((reason, i) => (
                        <li key={i}>{reason}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {mode === 'ML_TESTING' && failureReasons.some(r => r.includes('training pipeline could not be resolved') || r.includes('ML_TRAINING')) && (
                  <div style={{ marginTop: '12px', paddingTop: '10px', borderTop: '1px dashed var(--border-color)', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                    <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                      Fix: Run <strong>ML_TRAINING</strong> mode first to fit and save the training pipeline artifact.
                    </span>
                    <button className="btn btn-primary" onClick={handleSwitchToTraining}>
                      <RefreshCw size={13} /> Switch to ML_TRAINING Mode
                    </button>
                  </div>
                )}
              </div>
            </WorkstationPanel>
          )}

          {(checksFailed.length > 0 || checksPassed.length > 0 || valReport?.checks) && (
            <WorkstationPanel title="Validation Gate Diagnostic Checks">
              <div className="table-container">
                <table className="workstation-table">
                  <thead>
                    <tr>
                      <th>Check Name</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {valReport?.checks ? (
                      valReport.checks.map((check) => (
                        <tr key={check.check_id}>
                          <td style={{ fontWeight: 600 }}>{check.name}</td>
                          <td>
                            <StatusBadge status={check.status} />
                          </td>
                        </tr>
                      ))
                    ) : (
                      <>
                        {checksFailed.map((c) => (
                          <tr key={c}>
                            <td style={{ fontWeight: 600 }}>{c}</td>
                            <td>
                              <StatusBadge status="FAILED_VALIDATION" />
                            </td>
                          </tr>
                        ))}
                        {checksPassed.map((c) => (
                          <tr key={c}>
                            <td style={{ fontWeight: 600 }}>{c}</td>
                            <td>
                              <StatusBadge status="READY" />
                            </td>
                          </tr>
                        ))}
                      </>
                    )}
                  </tbody>
                </table>
              </div>
            </WorkstationPanel>
          )}

          {prepResult.preparation_id && (
            <WorkstationPanel title="Generated Preparation Artifacts (Preview, Copy & Download)">
              <ArtifactList
                datasetId={datasetId}
                preparationId={prepResult.preparation_id}
              />
            </WorkstationPanel>
          )}

          <div style={{ display: 'flex', justifyContent: 'center', gap: '12px' }}>
            {!isFailed ? (
              <button className="btn btn-primary" onClick={() => navigate('/exports')}>
                Open Export Center & Download Package <ArrowRight size={13} />
              </button>
            ) : (
              <button className="btn btn-secondary" onClick={() => setStep('CONFIG')}>
                <RefreshCw size={13} /> Return to Prep Configuration
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
