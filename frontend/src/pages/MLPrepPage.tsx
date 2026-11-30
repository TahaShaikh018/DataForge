import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDataset } from '../context/DatasetContext';
import { api } from '../api/client';
import { LeakageReport, MLPrepResponse } from '../types/api';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { StatusBadge } from '../components/common/StatusBadge';
import { PageHeader } from '../components/common/PageHeader';
import { WorkstationPanel } from '../components/common/WorkstationPanel';
import { NoDatasetSelected } from '../components/common/NoDatasetSelected';
import { ArtifactList } from '../components/artifacts/ArtifactList';
import { Cpu, ShieldAlert, AlertOctagon, CheckCircle2, Play, ArrowRight } from 'lucide-react';
import { getProfileColumns, getColumnRole } from '../utils/schemaUtils';

export const MLPrepPage: React.FC = () => {
  const navigate = useNavigate();
  const { datasetId, selectedVersionId, profile, updateAfterCleaning, refreshDataset } = useDataset();

  const [targetColumn, setTargetColumn] = useState<string>('');
  const [excludedColumns, setExcludedColumns] = useState<string[]>([]);
  const [splitStrategy, setSplitStrategy] = useState<'random' | 'stratified' | 'chronological' | 'grouped'>('random');
  const [trainRatio, setTrainRatio] = useState<number>(0.7);
  const [valRatio, setValRatio] = useState<number>(0.15);
  const [testRatio, setTestRatio] = useState<number>(0.15);
  const [seed, setSeed] = useState<number>(42);

  const [leakageReport, setLeakageReport] = useState<LeakageReport | null>(null);
  const [isScanningLeakage, setIsScanningLeakage] = useState<boolean>(false);
  const [isPreparing, setIsPreparing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [prepResult, setPrepResult] = useState<MLPrepResponse | null>(null);

  const allColumns = getProfileColumns(profile);

  useEffect(() => {
    if (profile && profile.schema_intelligence?.target_candidates?.length > 0) {
      const initialTarget = profile.schema_intelligence.target_candidates[0];
      setTargetColumn(initialTarget);
    }
  }, [profile]);

  useEffect(() => {
    if (!datasetId || !targetColumn) return;

    const runLeakageScan = async () => {
      setIsScanningLeakage(true);
      setError(null);
      try {
        const report = await api.scanLeakage(datasetId, targetColumn, selectedVersionId || undefined);
        setLeakageReport(report);
      } catch (err: any) {
        setError(err.detail || err.message || 'Leakage scan failed.');
      } finally {
        setIsScanningLeakage(false);
      }
    };

    runLeakageScan();
  }, [datasetId, targetColumn, selectedVersionId]);

  if (!datasetId) {
    return <NoDatasetSelected pageTitle="ML Preparation Studio & Leakage Gate" />;
  }

  const toggleExclusion = (col: string) => {
    setExcludedColumns((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const handleExecuteMLPrep = async () => {
    if (!datasetId || !targetColumn) return;

    setIsPreparing(true);
    setError(null);

    try {
      const result = await api.prepareML(
        datasetId,
        {
          target_column: targetColumn,
          excluded_columns: excludedColumns,
          split_strategy: splitStrategy,
          split_ratios: { train: trainRatio, val: valRatio, test: testRatio },
          random_seed: seed
        },
        selectedVersionId || undefined
      );

      const trainRows = result.split_summary?.shapes?.train?.[0] ?? result.split_summary?.train_shape?.[0] ?? result.split_summary?.train_rows ?? 0;
      const stepsCount = result.pipeline_manifest?.pipeline_step_count ?? result.pipeline_manifest?.steps?.length ?? result.pipeline_manifest?.pipeline_steps?.length ?? 0;

      if (trainRows === 0 || stepsCount === 0) {
        setError(`ML Preparation failed: Train rows count is ${trainRows} and pipeline steps fitted is ${stepsCount}.`);
        setPrepResult(null);
        return;
      }

      setPrepResult(result);
      if (result.new_version_id) {
        updateAfterCleaning(result.new_version_id);
      } else {
        await refreshDataset();
      }
    } catch (err: any) {
      setError(err.detail || err.message || 'ML preparation failed.');
    } finally {
      setIsPreparing(false);
    }
  };

  const allLeakageItems = leakageReport?.items || [];
  const activeLeakageItems = allLeakageItems.filter((item) => !excludedColumns.includes(item.feature));
  const excludedLeakageItems = allLeakageItems.filter((item) => excludedColumns.includes(item.feature));

  const activeConfirmedCount = activeLeakageItems.filter((item) => item.severity === 'CONFIRMED').length;
  const activePotentialCount = activeLeakageItems.filter((item) => item.severity === 'POTENTIAL').length;

  const leakageStatus: 'PASS' | 'WARNING' | 'BLOCKED' = activeConfirmedCount > 0
    ? 'BLOCKED'
    : activePotentialCount > 0
    ? 'WARNING'
    : 'PASS';

  const isBlocked = leakageStatus === 'BLOCKED';

  const trainCount = prepResult?.split_summary?.shapes?.train?.[0] ?? prepResult?.split_summary?.train_shape?.[0] ?? prepResult?.split_summary?.train_rows ?? 0;
  const valCount = prepResult?.split_summary?.shapes?.val?.[0] ?? prepResult?.split_summary?.val_shape?.[0] ?? prepResult?.split_summary?.val_rows ?? 0;
  const testCount = prepResult?.split_summary?.shapes?.test?.[0] ?? prepResult?.split_summary?.test_shape?.[0] ?? prepResult?.split_summary?.test_rows ?? 0;
  const stepsFittedCount = prepResult?.pipeline_manifest?.pipeline_step_count ?? prepResult?.pipeline_manifest?.steps?.length ?? prepResult?.pipeline_manifest?.pipeline_steps?.length ?? 0;

  return (
    <div>
      <PageHeader
        title="ML Preparation Studio & Leakage Gate"
        description="Train-only pipeline fitting, feature exclusion matrix, and cross-split leakage protection."
      />

      {error && <ErrorMessage title="ML Prep Error" message={error} />}

      {isScanningLeakage ? (
        <LoadingSpinner message="Scanning dataset for target leakage & contamination..." />
      ) : leakageReport && (
        <div
          style={{
            background: isBlocked
              ? 'var(--status-risk-bg)'
              : leakageStatus === 'WARNING'
              ? 'var(--status-review-bg)'
              : 'var(--status-safe-bg)',
            border: `1px solid ${
              isBlocked
                ? 'var(--status-risk-border)'
                : leakageStatus === 'WARNING'
                ? 'var(--status-review-border)'
                : 'var(--status-safe-border)'
            }`,
            borderRadius: 'var(--radius-sm)',
            padding: '12px 16px',
            marginBottom: '16px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between'
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            {isBlocked ? (
              <AlertOctagon size={20} style={{ color: 'var(--status-risk)' }} />
            ) : leakageStatus === 'WARNING' ? (
              <ShieldAlert size={20} style={{ color: 'var(--status-review)' }} />
            ) : (
              <CheckCircle2 size={20} style={{ color: 'var(--status-safe)' }} />
            )}
            <div>
              <div style={{ fontSize: '13px', fontWeight: 700 }}>
                Target Leakage Gate: {leakageStatus}
                {excludedLeakageItems.length > 0 && !isBlocked && (
                  <span style={{ fontSize: '11px', color: 'var(--status-safe)', marginLeft: '8px', fontWeight: 'normal' }}>
                    (Resolved by feature exclusion)
                  </span>
                )}
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px' }}>
                {isBlocked
                  ? `Target leakage detected in active features [${activeLeakageItems.map((i) => i.feature).join(', ')}]! Exclude leaking features to unblock preparation.`
                  : excludedLeakageItems.length > 0
                  ? `Target leakage feature(s) [${excludedLeakageItems.map((i) => i.feature).join(', ')}] selected for exclusion. Gate unblocked and PASSED.`
                  : leakageStatus === 'WARNING'
                  ? 'High correlation features detected. Review recommended before training.'
                  : 'Zero target leakage or contamination detected across active features.'}
              </div>
            </div>
          </div>
          <StatusBadge status={leakageStatus} />
        </div>
      )}

      {prepResult ? (
        <WorkstationPanel>
          <div style={{ textAlign: 'center', padding: '24px 16px' }}>
            <CheckCircle2 size={36} style={{ color: 'var(--status-safe)', margin: '0 auto 10px' }} />
            <h2 style={{ fontSize: '16px', fontWeight: 700, marginBottom: '6px' }}>
              ML Preparation Pipeline Fitted Successfully
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '12px', marginBottom: '16px' }}>
              Preparation Artifact: <strong style={{ color: 'var(--status-safe)' }} className="font-mono">{prepResult.preparation_id || 'ERROR_MISSING_ID'}</strong>
            </p>

            <div style={{ background: 'var(--bg-app)', borderRadius: 'var(--radius-sm)', padding: '12px', fontSize: '11px', marginBottom: '16px', textAlign: 'left', border: '1px solid var(--border-color)' }}>
              <div>Split Strategy: <strong>{prepResult.split_summary?.strategy}</strong></div>
              <div>Train Rows: <strong>{trainCount}</strong> | Val Rows: <strong>{valCount}</strong> | Test Rows: <strong>{testCount}</strong></div>
              <div>Pipeline Steps Fitted: <strong>{stepsFittedCount}</strong> (Fitted on Train Split Only)</div>
            </div>

            {prepResult.preparation_id && (
              <div style={{ textAlign: 'left', marginBottom: '16px' }}>
                <ArtifactList
                  datasetId={datasetId}
                  preparationId={prepResult.preparation_id}
                  title="Fitted ML Artifact Package (Preview, Copy & Download)"
                />
              </div>
            )}

            <div style={{ display: 'flex', justifyContent: 'center', gap: '8px' }}>
              <button className="btn btn-secondary" onClick={() => setPrepResult(null)}>
                Reconfigure Parameters
              </button>
              <button className="btn btn-primary" onClick={() => navigate('/prep-gate')}>
                Proceed to Final Preparation Gate <ArrowRight size={13} />
              </button>
            </div>
          </div>
        </WorkstationPanel>
      ) : (
        <div className="grid-cols-2">
          {/* CONFIG PANEL */}
          <WorkstationPanel
            title={
              <>
                <Cpu size={15} /> Transformation & Splitting Parameters
              </>
            }
          >
            <div className="form-group" style={{ marginBottom: '10px' }}>
              <label className="form-label">Target Column (*)</label>
              <select
                className="form-select"
                value={targetColumn}
                onChange={(e) => setTargetColumn(e.target.value)}
              >
                {allColumns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>
            </div>

            <div className="form-group" style={{ marginBottom: '10px' }}>
              <label className="form-label">Data Split Strategy</label>
              <select
                className="form-select"
                value={splitStrategy}
                onChange={(e) => setSplitStrategy(e.target.value as any)}
              >
                <option value="random">random (Stratified if Classification)</option>
                <option value="stratified">stratified</option>
                <option value="chronological">chronological (Temporal)</option>
                <option value="grouped">grouped (Zero-Entity Overlap)</option>
              </select>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '8px', marginBottom: '12px' }}>
              <div>
                <label className="form-label">Train %</label>
                <input
                  type="number"
                  step="0.05"
                  className="form-input font-mono"
                  value={trainRatio}
                  onChange={(e) => setTrainRatio(parseFloat(e.target.value))}
                />
              </div>
              <div>
                <label className="form-label">Val %</label>
                <input
                  type="number"
                  step="0.05"
                  className="form-input font-mono"
                  value={valRatio}
                  onChange={(e) => setValRatio(parseFloat(e.target.value))}
                />
              </div>
              <div>
                <label className="form-label">Test %</label>
                <input
                  type="number"
                  step="0.05"
                  className="form-input font-mono"
                  value={testRatio}
                  onChange={(e) => setTestRatio(parseFloat(e.target.value))}
                />
              </div>
            </div>

            <div className="form-group" style={{ marginBottom: '14px' }}>
              <label className="form-label">Random Seed</label>
              <input
                type="number"
                className="form-input font-mono"
                value={seed}
                onChange={(e) => setSeed(parseInt(e.target.value))}
              />
            </div>

            <button
              className="btn btn-primary"
              style={{ width: '100%' }}
              onClick={handleExecuteMLPrep}
              disabled={isBlocked || isPreparing || !targetColumn}
            >
              <Play size={13} /> {isPreparing ? 'Fitting ML Pipeline...' : 'Fit & Transform ML Pipeline'}
            </button>
            {isBlocked && (
              <p style={{ color: 'var(--status-risk)', fontSize: '11px', textAlign: 'center', marginTop: '6px' }}>
                Execution disabled: Target leakage gate is BLOCKED.
              </p>
            )}
          </WorkstationPanel>

          {/* FEATURE EXCLUSION PANEL */}
          <WorkstationPanel title="Feature Exclusion Selector">
            <p style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '10px' }}>
              Select features to exclude manually from downstream model training:
            </p>

            <div className="table-container" style={{ maxHeight: '280px', overflowY: 'auto' }}>
              <table className="workstation-table">
                <thead>
                  <tr>
                    <th style={{ width: '40px', textAlign: 'center' }}>Exclude</th>
                    <th>Column Name</th>
                    <th>Inferred Role</th>
                  </tr>
                </thead>
                <tbody>
                  {allColumns
                    .filter((c) => c !== targetColumn)
                    .map((col) => (
                      <tr key={col}>
                        <td style={{ textAlign: 'center' }}>
                          <input
                            type="checkbox"
                            checked={excludedColumns.includes(col)}
                            onChange={() => toggleExclusion(col)}
                          />
                        </td>
                        <td className="font-mono" style={{ fontWeight: 600 }}>{col}</td>
                        <td>
                          <span className="badge badge-info">{getColumnRole(profile, col)}</span>
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </WorkstationPanel>
        </div>
      )}
    </div>
  );
};
