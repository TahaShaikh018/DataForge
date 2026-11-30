import React, { useState, useEffect } from 'react';
import { RuleAction, PreparationPlan, RiskTier } from '../../types/api';
import { X, Plus, Trash2, Sliders } from 'lucide-react';

interface EditCleaningPlanModalProps {
  isOpen: boolean;
  plan: PreparationPlan | null;
  selectedActionIds: string[];
  availableColumns: string[];
  onSave: (updatedActions: RuleAction[], updatedSelectedActionIds: string[]) => void;
  onCancel: () => void;
}

export const EditCleaningPlanModal: React.FC<EditCleaningPlanModalProps> = ({
  isOpen,
  plan,
  selectedActionIds,
  availableColumns,
  onSave,
  onCancel
}) => {
  const [editableActions, setEditableActions] = useState<RuleAction[]>([]);
  const [enabledIds, setEnabledIds] = useState<string[]>([]);
  
  // Add action form state
  const [showAddForm, setShowAddForm] = useState<boolean>(false);
  const [newOp, setNewOp] = useState<string>('median_imputation');
  const [newCol, setNewCol] = useState<string>('');
  const [newFillVal, setNewFillVal] = useState<string>('');

  useEffect(() => {
    if (plan && plan.canonical_actions) {
      setEditableActions(JSON.parse(JSON.stringify(plan.canonical_actions)));
      setEnabledIds([...selectedActionIds]);
    }
  }, [plan, selectedActionIds, isOpen]);

  useEffect(() => {
    if (availableColumns.length > 0 && !newCol) {
      setNewCol(availableColumns[0]);
    }
  }, [availableColumns]);

  if (!isOpen || !plan) return null;

  const toggleEnable = (id: string) => {
    setEnabledIds((prev) =>
      prev.includes(id) ? prev.filter((i) => i !== id) : [...prev, id]
    );
  };

  const removeAction = (id: string) => {
    setEditableActions((prev) => prev.filter((a) => a.action_id !== id));
    setEnabledIds((prev) => prev.filter((i) => i !== id));
  };

  const updateActionParam = (actionId: string, paramKey: string, val: any) => {
    setEditableActions((prev) =>
      prev.map((act) => {
        if (act.action_id !== actionId) return act;
        const newParams = { ...act.parameters, [paramKey]: val };
        
        let newOp = act.operation;
        let newReason = act.reason;
        let newEffect = act.expected_effect;

        if (paramKey === 'strategy') {
          if (val === 'median') newOp = 'median_imputation';
          else if (val === 'mean') newOp = 'mean_imputation';
          else if (val === 'mode') newOp = 'mode_imputation';
          else if (val === 'constant') newOp = 'constant_imputation';
          newReason = `Imputing missing values in column '${act.column || (act.target_columns && act.target_columns[0]) || ''}' using ${val} strategy.`;
          newEffect = `Fills missing values using ${val} imputation.`;
        }

        return {
          ...act,
          operation: newOp,
          reason: newReason,
          expected_effect: newEffect,
          parameters: newParams
        };
      })
    );
  };

  const handleAddAction = (e: React.FormEvent) => {
    e.preventDefault();
    const newId = `action_user_${Date.now()}_${Math.random().toString(36).substr(2, 4)}`;
    
    let riskLevel: RiskTier = 'SAFE';
    let reqApp = false;
    let reason = '';
    let effect = '';
    const params: Record<string, any> = {};

    if (newOp.includes('imputation')) {
      params.impute_value = newFillVal || '0';
      reason = `User added: Impute missing values in '${newCol}' using ${newOp.replace('_imputation', '')}.`;
      effect = `Fills null cells in '${newCol}'.`;
    } else if (newOp === 'drop_column') {
      riskLevel = 'HIGH_RISK';
      reqApp = true;
      reason = `User added: Drop column '${newCol}'.`;
      effect = `Removes column '${newCol}' from output dataset.`;
    } else if (newOp === 'remove_exact_duplicates') {
      reason = `User added: Remove exact duplicate rows.`;
      effect = `Removes duplicate rows across all columns.`;
    } else if (newOp === 'trim_whitespace') {
      reason = `User added: Trim whitespace in '${newCol}'.`;
      effect = `Trims leading and trailing spaces in '${newCol}'.`;
    } else if (newOp === 'cap_outliers') {
      riskLevel = 'REVIEW';
      reqApp = true;
      reason = `User added: Cap statistical outliers in '${newCol}'.`;
      effect = `Clips outliers to IQR bounds in '${newCol}'.`;
    } else {
      reason = `User added operation '${newOp}' on '${newCol}'.`;
      effect = `Applies ${newOp} to '${newCol}'.`;
    }

    const newAction: RuleAction = {
      action_id: newId,
      rule_id: `RULE_USER_CUSTOM_${newOp.toUpperCase()}`,
      operation: newOp,
      risk_level: riskLevel,
      risk: riskLevel,
      column: newOp === 'remove_exact_duplicates' ? null : newCol,
      target_columns: newOp === 'remove_exact_duplicates' ? [] : [newCol],
      issue: 'custom_rule',
      reason,
      expected_effect: effect,
      affected_cells_count: 0,
      parameters: params,
      requires_approval: reqApp
    };

    setEditableActions((prev) => [...prev, newAction]);
    setEnabledIds((prev) => [...prev, newId]);
    setShowAddForm(false);
    setNewFillVal('');
  };

  const handleSave = () => {
    onSave(editableActions, enabledIds);
  };

  return (
    <div style={{
      position: 'fixed',
      top: 0,
      left: 0,
      right: 0,
      bottom: 0,
      background: 'rgba(15, 23, 42, 0.75)',
      backdropFilter: 'blur(4px)',
      zIndex: 1000,
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      padding: '24px'
    }}>
      <div style={{
        background: 'var(--bg-panel)',
        border: '1px solid var(--border-color)',
        borderRadius: 'var(--radius-lg)',
        width: '100%',
        maxWidth: '900px',
        maxHeight: '90vh',
        display: 'flex',
        flexDirection: 'column',
        boxShadow: 'var(--shadow-xl)',
        overflow: 'hidden'
      }}>
        {/* Header */}
        <div style={{
          padding: '16px 20px',
          borderBottom: '1px solid var(--border-color)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          background: 'var(--bg-app)'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <div style={{
              width: '32px',
              height: '32px',
              borderRadius: 'var(--radius-sm)',
              background: 'rgba(37,99,235,0.15)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--accent-primary)'
            }}>
              <Sliders size={16} />
            </div>
            <div>
              <h2 style={{ fontSize: '16px', fontWeight: 700, color: 'var(--text-main)', margin: 0 }}>
                Edit Cleaning Plan
              </h2>
              <p style={{ fontSize: '11px', color: 'var(--text-muted)', margin: '2px 0 0' }}>
                Enable/disable actions, adjust parameter strategies, remove actions, or add custom rules.
              </p>
            </div>
          </div>
          <button
            onClick={onCancel}
            style={{
              background: 'transparent',
              border: 'none',
              color: 'var(--text-dim)',
              cursor: 'pointer',
              padding: '4px',
              borderRadius: '4px'
            }}
          >
            <X size={18} />
          </button>
        </div>

        {/* Body Content */}
        <div style={{ padding: '16px 20px', overflowY: 'auto', flex: 1, display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {/* Top Actions Bar */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              Actions enabled for execution: <strong style={{ color: 'var(--accent-primary)' }}>{enabledIds.length}</strong> of <strong>{editableActions.length}</strong>
            </div>

            <button
              className="btn btn-secondary"
              onClick={() => setShowAddForm(!showAddForm)}
              style={{ fontSize: '11px', height: '28px', gap: '6px' }}
            >
              <Plus size={13} /> {showAddForm ? 'Close Add Form' : 'Add Cleaning Action'}
            </button>
          </div>

          {/* Add Action Form */}
          {showAddForm && (
            <form
              onSubmit={handleAddAction}
              style={{
                background: 'var(--bg-app)',
                border: '1px solid var(--accent-primary)',
                borderRadius: 'var(--radius-md)',
                padding: '14px',
                display: 'grid',
                gridTemplateColumns: '1fr 1fr 1fr auto',
                gap: '10px',
                alignItems: 'end'
              }}
            >
              <div>
                <label style={{ fontSize: '10px', fontWeight: 600, color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>
                  Operation Type
                </label>
                <select
                  value={newOp}
                  onChange={(e) => setNewOp(e.target.value)}
                  style={{
                    width: '100%',
                    height: '30px',
                    fontSize: '11px',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-color)',
                    background: 'var(--bg-panel)',
                    color: 'var(--text-main)',
                    padding: '0 8px'
                  }}
                >
                  <option value="median_imputation">Median Imputation</option>
                  <option value="mean_imputation">Mean Imputation</option>
                  <option value="mode_imputation">Mode Imputation</option>
                  <option value="constant_imputation">Constant Value Imputation</option>
                  <option value="trim_whitespace">Trim String Whitespace</option>
                  <option value="drop_column">Drop Column</option>
                  <option value="remove_exact_duplicates">Remove Exact Duplicates</option>
                  <option value="cap_outliers">Cap Outliers (IQR)</option>
                  <option value="flag_outliers">Flag Outliers for Review</option>
                </select>
              </div>

              <div>
                <label style={{ fontSize: '10px', fontWeight: 600, color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>
                  Target Column
                </label>
                <select
                  value={newCol}
                  onChange={(e) => setNewCol(e.target.value)}
                  disabled={newOp === 'remove_exact_duplicates'}
                  style={{
                    width: '100%',
                    height: '30px',
                    fontSize: '11px',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-color)',
                    background: 'var(--bg-panel)',
                    color: 'var(--text-main)',
                    padding: '0 8px'
                  }}
                >
                  {availableColumns.length > 0 ? (
                    availableColumns.map((c) => (
                      <option key={c} value={c}>{c}</option>
                    ))
                  ) : (
                    <option value="">(Dataset-wide / All)</option>
                  )}
                </select>
              </div>

              <div>
                <label style={{ fontSize: '10px', fontWeight: 600, color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>
                  {newOp === 'constant_imputation' ? 'Custom Fill Value' : 'Parameter Notes'}
                </label>
                <input
                  type="text"
                  placeholder={newOp === 'constant_imputation' ? 'e.g. 0 or N/A' : 'Default policy'}
                  value={newFillVal}
                  onChange={(e) => setNewFillVal(e.target.value)}
                  disabled={newOp !== 'constant_imputation'}
                  style={{
                    width: '100%',
                    height: '30px',
                    fontSize: '11px',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-color)',
                    background: 'var(--bg-panel)',
                    color: 'var(--text-main)',
                    padding: '0 8px'
                  }}
                />
              </div>

              <button
                type="submit"
                className="btn btn-primary"
                style={{ height: '30px', fontSize: '11px' }}
              >
                Add Action
              </button>
            </form>
          )}

          {/* Action List Table */}
          <div className="table-container" style={{ border: '1px solid var(--border-color)', borderRadius: 'var(--radius-md)' }}>
            <table className="workstation-table">
              <thead>
                <tr>
                  <th style={{ width: '36px', textAlign: 'center' }}>Enable</th>
                  <th style={{ width: '180px' }}>Operation</th>
                  <th>Target Column</th>
                  <th>Strategy / Parameter Edit</th>
                  <th>Risk Tier</th>
                  <th style={{ width: '50px', textAlign: 'center' }}>Remove</th>
                </tr>
              </thead>
              <tbody>
                {editableActions.length === 0 ? (
                  <tr>
                    <td colSpan={6} style={{ textAlign: 'center', padding: '24px', color: 'var(--text-dim)', fontSize: '12px' }}>
                      No cleaning actions in current plan. Click "+ Add Cleaning Action" above to configure rules.
                    </td>
                  </tr>
                ) : (
                  editableActions.map((act) => {
                    const isEnabled = enabledIds.includes(act.action_id);
                    const risk = act.risk_level || act.risk || 'SAFE';
                    const targetColStr = act.column || (act.target_columns && act.target_columns.join(', ')) || 'Dataset-wide';

                    return (
                      <tr key={act.action_id} style={{ opacity: isEnabled ? 1 : 0.55 }}>
                        <td style={{ textAlign: 'center' }}>
                          <input
                            type="checkbox"
                            checked={isEnabled}
                            onChange={() => toggleEnable(act.action_id)}
                          />
                        </td>
                        <td style={{ fontWeight: 600 }}>
                          <div style={{ fontSize: '12px' }}>{act.operation}</div>
                          <div style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>
                            {act.reason}
                          </div>
                        </td>
                        <td className="font-mono" style={{ fontSize: '11px' }}>
                          {targetColStr}
                        </td>
                        <td>
                          {act.operation.includes('imputation') ? (
                            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                              <select
                                value={act.operation.replace('_imputation', '')}
                                onChange={(e) => updateActionParam(act.action_id, 'strategy', e.target.value)}
                                style={{
                                  height: '26px',
                                  fontSize: '10px',
                                  borderRadius: 'var(--radius-sm)',
                                  border: '1px solid var(--border-color)',
                                  background: 'var(--bg-app)',
                                  color: 'var(--text-main)',
                                  padding: '0 4px'
                                }}
                              >
                                <option value="median">Median</option>
                                <option value="mean">Mean</option>
                                <option value="mode">Mode</option>
                                <option value="constant">Constant</option>
                              </select>
                              {act.parameters?.impute_value !== undefined && (
                                <span className="font-mono" style={{ fontSize: '10px', color: 'var(--text-dim)' }}>
                                  val={String(act.parameters.impute_value)}
                                </span>
                              )}
                            </div>
                          ) : act.operation === 'flag_outliers' || act.operation === 'cap_outliers' ? (
                            <select
                              value={act.operation}
                              onChange={(e) => {
                                const newOp = e.target.value;
                                setEditableActions((prev) =>
                                  prev.map((a) => (a.action_id === act.action_id ? { ...a, operation: newOp } : a))
                                );
                              }}
                              style={{
                                height: '26px',
                                fontSize: '10px',
                                borderRadius: 'var(--radius-sm)',
                                border: '1px solid var(--border-color)',
                                background: 'var(--bg-app)',
                                color: 'var(--text-main)',
                                padding: '0 4px'
                              }}
                            >
                              <option value="flag_outliers">Flag Only</option>
                              <option value="cap_outliers">Cap Outliers (IQR)</option>
                            </select>
                          ) : (
                            <span style={{ fontSize: '11px', color: 'var(--text-dim)' }}>Standard Policy</span>
                          )}
                        </td>
                        <td>
                          <span style={{
                            padding: '2px 8px',
                            borderRadius: '10px',
                            fontSize: '10px',
                            fontWeight: 700,
                            background: risk === 'HIGH_RISK' ? 'rgba(239,68,68,0.15)' : risk === 'REVIEW' ? 'rgba(245,158,11,0.15)' : 'rgba(16,185,129,0.15)',
                            color: risk === 'HIGH_RISK' ? '#ef4444' : risk === 'REVIEW' ? '#f59e0b' : '#10b981'
                          }}>
                            {risk.replace('_', ' ')}
                          </span>
                        </td>
                        <td style={{ textAlign: 'center' }}>
                          <button
                            onClick={() => removeAction(act.action_id)}
                            style={{
                              background: 'transparent',
                              border: 'none',
                              color: '#ef4444',
                              cursor: 'pointer',
                              padding: '4px',
                              borderRadius: '4px'
                            }}
                            title="Remove action from plan"
                          >
                            <Trash2 size={14} />
                          </button>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Footer Controls */}
        <div style={{
          padding: '12px 20px',
          borderTop: '1px solid var(--border-color)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          background: 'var(--bg-app)'
        }}>
          <button className="btn btn-secondary" onClick={onCancel} style={{ fontSize: '11px' }}>
            Cancel
          </button>
          <button className="btn btn-primary" onClick={handleSave} style={{ fontSize: '11px' }}>
            Save Plan Changes ({enabledIds.length} Enabled)
          </button>
        </div>
      </div>
    </div>
  );
};
