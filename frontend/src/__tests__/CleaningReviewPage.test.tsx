// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import React from 'react';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { CleaningReviewPage } from '../pages/CleaningReviewPage';
import { EditCleaningPlanModal } from '../components/cleaning/EditCleaningPlanModal';
import { PreparationPlan, ProfileResults } from '../types/api';

// Mock dependencies
const mockNavigate = vi.fn();
vi.mock('react-router-dom', () => ({
  useNavigate: () => mockNavigate,
  useLocation: () => ({ pathname: '/review' })
}));

const mockDatasetContext = {
  datasetId: 'ds_test_123',
  selectedVersionId: 'v1',
  updateAfterCleaning: vi.fn(),
  profile: null as ProfileResults | null
};

vi.mock('../context/DatasetContext', () => ({
  useDataset: () => mockDatasetContext
}));

vi.mock('../api/client', () => ({
  api: {
    generateCleaningPlan: vi.fn().mockResolvedValue({
      plan_id: 'plan_test_123',
      dataset_id: 'ds_test_123',
      input_version_id: 'v1',
      created_at: new Date().toISOString(),
      canonical_actions: [
        {
          action_id: 'act_001',
          rule_id: 'RULE_NUMERICAL_MISSING',
          operation: 'median_imputation',
          risk_level: 'SAFE',
          target_columns: ['age'],
          column: 'age',
          reason: 'Fills 5 missing values in age',
          expected_effect: 'Fills nulls',
          affected_cells_count: 5,
          parameters: { impute_value: 30 }
        }
      ]
    }),
    executeCleaning: vi.fn().mockResolvedValue({
      status: 'SUCCESS',
      dataset_id: 'ds_test_123',
      input_version_id: 'v1',
      new_version_id: 'v2',
      actions_executed_count: 1,
      audit_logs: []
    })
  }
}));

describe('CleaningReviewPage & EditCleaningPlanModal Regression Tests', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    cleanup();
  });

  it('renders EditCleaningPlanModal and preserves plan on cancel', () => {
    const mockPlan: PreparationPlan = {
      plan_id: 'plan_001',
      dataset_id: 'ds_001',
      source_version_id: 'v1',
      created_at: '2026-09-11',
      canonical_actions: [
        {
          action_id: 'act_1',
          rule_id: 'RULE_1',
          operation: 'median_imputation',
          risk_level: 'SAFE',
          target_columns: ['score'],
          column: 'score',
          reason: 'Impute score',
          expected_effect: 'Fills nulls',
          affected_cells_count: 3,
          parameters: { impute_value: 85 }
        }
      ]
    };

    const handleSave = vi.fn();
    const handleCancel = vi.fn();

    render(
      <EditCleaningPlanModal
        isOpen={true}
        plan={mockPlan}
        selectedActionIds={['act_1']}
        availableColumns={['score', 'age']}
        onSave={handleSave}
        onCancel={handleCancel}
      />
    );

    expect(screen.getByText('Edit Cleaning Plan')).toBeDefined();
    expect(screen.getByText('median_imputation')).toBeDefined();

    // Click Cancel
    const cancelBtn = screen.getByText('Cancel');
    fireEvent.click(cancelBtn);
    expect(handleCancel).toHaveBeenCalledTimes(1);
    expect(handleSave).not.toHaveBeenCalled();
  });

  it('allows adding custom action and saving plan changes', async () => {
    const mockPlan: PreparationPlan = {
      plan_id: 'plan_002',
      dataset_id: 'ds_002',
      source_version_id: 'v1',
      created_at: '2026-09-11',
      canonical_actions: []
    };

    const handleSave = vi.fn();
    const handleCancel = vi.fn();

    render(
      <EditCleaningPlanModal
        isOpen={true}
        plan={mockPlan}
        selectedActionIds={[]}
        availableColumns={['feature_x', 'feature_y']}
        onSave={handleSave}
        onCancel={handleCancel}
      />
    );

    // Open add action form
    const addBtn = screen.getByText('Add Cleaning Action');
    fireEvent.click(addBtn);

    expect(screen.getByText('Operation Type')).toBeDefined();

    // Submit Add Action form
    const submitBtn = screen.getByRole('button', { name: 'Add Action' });
    fireEvent.submit(submitBtn.closest('form')!);

    // Save plan changes
    const saveBtn = screen.getByRole('button', { name: /Save Plan Changes/i });
    fireEvent.click(saveBtn);

    expect(handleSave).toHaveBeenCalledTimes(1);
    const [savedActions, savedSelectedIds] = handleSave.mock.calls[0];
    expect(savedActions.length).toBe(1);
    expect(savedSelectedIds.length).toBe(1);
  });

  it('dynamically displays Execution Log for 0 duplicate rows vs N duplicate rows', async () => {
    // 1. Profile with 0 duplicate rows
    mockDatasetContext.profile = {
      dataset_metadata: {
        dataset_id: 'ds_001',
        original_filename: 'data.csv',
        file_extension: 'csv',
        file_size_bytes: 1024,
        raw_file_path: '/path',
        ingestion_timestamp: '2026-09-11',
        engine_version: '1.0'
      },
      dataset_summary: {
        total_rows: 100,
        total_columns: 5,
        memory_estimate_mb: 0.1,
        file_size_bytes: 1024,
        duplicate_rows_count: 0,
        exact_duplicate_row_indices: []
      },
      schema_intelligence: {
        column_roles: { a: 'numerical' },
        target_candidates: [],
        identifier_candidates: [],
        datetime_candidates: [],
        constant_columns: [],
        high_cardinality_categoricals: []
      },
      statistical_profiles: {},
      missingness_summary: { total_missing_cells: 0 }
    };

    const { rerender } = render(<CleaningReviewPage />);

    await waitFor(() => {
      expect(screen.getByText('No duplicate rows found')).toBeDefined();
    });

    // 2. Profile with 15 duplicate rows
    mockDatasetContext.profile = {
      ...mockDatasetContext.profile,
      dataset_summary: {
        ...mockDatasetContext.profile.dataset_summary,
        duplicate_rows_count: 15
      }
    };

    rerender(<CleaningReviewPage />);

    await waitFor(() => {
      expect(screen.getByText('15 duplicate rows found')).toBeDefined();
    });
  });
});
