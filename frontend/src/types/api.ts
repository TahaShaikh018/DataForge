// Exact TypeScript definitions aligned with FastAPI backend Pydantic models

export type FindingSeverity = 'HIGH' | 'MEDIUM' | 'LOW' | 'INFO';
export type RiskTier = 'SAFE' | 'REVIEW' | 'HIGH_RISK';
export type ReadinessStatus = 'DRAFT' | 'VALIDATING' | 'READY' | 'READY_WITH_WARNINGS' | 'BLOCKED' | 'FAILED_VALIDATION';
export type LeakageStatus = 'PASS' | 'WARNING' | 'BLOCKED';

export interface DatasetSummaryItem {
  dataset_id: string;
  original_filename: string;
  ingestion_timestamp: string;
  total_rows: number;
  total_columns: number;
  file_size_bytes: number;
}

export interface DatasetMetadata {
  dataset_id: string;
  original_filename: string;
  file_extension: string;
  file_size_bytes: number;
  raw_file_path: string;
  ingestion_timestamp: string;
  engine_version: string;
  original_headers?: string[];
}

export interface DatasetSummary {
  total_rows: number;
  total_columns: number;
  memory_estimate_mb: number;
  file_size_bytes: number;
  duplicate_rows_count: number;
  exact_duplicate_row_indices: number[];
  missing_cells_percentage?: number;
}

export interface ColumnProfile {
  column_name: string;
  inferred_role: string;
  python_dtype: string;
  non_null_count: number;
  null_count: number;
  null_percentage: number;
  unique_count: number;
  sample_values: any[];
}

export interface SchemaIntelligence {
  column_roles: Record<string, string>;
  column_classifications?: Record<string, any>;
  target_candidates: string[];
  identifier_candidates: string[];
  datetime_candidates: string[];
  constant_columns: string[];
  high_cardinality_categoricals: string[];
}

export interface ProfileResults {
  dataset_metadata: DatasetMetadata;
  dataset_summary: DatasetSummary;
  schema_intelligence: SchemaIntelligence;
  statistical_profiles: Record<string, any>;
  missingness_summary: Record<string, any>;
  column_profiles?: Record<string, ColumnProfile | any>;
}

export interface PreviewResponse {
  dataset_id: string;
  preview_rows_count: number;
  total_rows: number;
  columns: string[];
  data: Record<string, any>[];
}

export interface RuleAction {
  action_id: string;
  rule_id: string;
  operation: string;
  risk_level: RiskTier;
  risk?: RiskTier;
  column?: string | null;
  target_columns: string[];
  issue?: string;
  reason: string;
  expected_effect: string;
  affected_cells_count: number;
  parameters: Record<string, any>;
  evidence?: Record<string, any>;
  requires_approval?: boolean;
  confidence?: number;
}

export interface PreparationPlan {
  plan_id: string;
  dataset_id: string;
  source_version_id: string;
  plan_revision?: number;
  created_at?: string;
  updated_at?: string;
  engine_version?: string;
  canonical_plan_hash?: string;
  selected_actions_hash?: string;
  status?: string;
  selected_action_ids?: string[];
  canonical_actions: RuleAction[];
}

export interface AuditLogEntry {
  event_id: string;
  dataset_id: string;
  action_id: string;
  rule_id: string;
  operation: string;
  target_columns: string[];
  affected_cells_count: number;
  risk_level: RiskTier;
  source_version_id?: string;
  input_version_id?: string;
  output_version_id: string;
  removed_rows?: number;
  timestamp: string;
  execution_status: string;
}

export interface CleanResponse {
  status: string;
  dataset_id: string;
  source_version_id: string;
  new_version_id: string;
  actions_executed_count: number;
  audit_logs: AuditLogEntry[];
}

export interface LineageVersion {
  version_id: string;
  version_name?: string;
  version_kind?: string;
  is_complete_dataset?: boolean;
  is_ml_artifact?: boolean;
  parent_version_id: string | null;
  preparation_id?: string | null;
  timestamp?: string;
  created_at?: string;
  rows?: number;
  rows_count?: number;
  cols?: number;
  columns_count?: number;
  status?: string;
  applied_operation?: Record<string, any>;
  applied_transformation?: Record<string, any>;
  removed_rows_info?: Record<string, any>;
}

export interface LineageTree {
  dataset_id: string;
  root_version_id?: string;
  current_version_id?: string;
  latest_preparation_id?: string | null;
  versions: LineageVersion[] | Record<string, LineageVersion>;
}

export interface EDAFinding {
  finding_id: string;
  analysis_id: string;
  dataset_version: string;
  rule_id: string;
  title: string;
  description: string;
  severity: FindingSeverity;
  evidence: Record<string, any>;
  recommendation: string;
}

export interface EDAReport {
  metadata: {
    analysis_id: string;
    dataset_id: string;
    dataset_version: string;
    generated_at: string;
  };
  overview: Record<string, any>;
  target_analysis?: Record<string, any>;
  distributions: any[];
  numerical_stats: any[];
  categorical_stats: any[];
  missingness: Record<string, any>;
  outliers: Record<string, any>;
  correlations: Record<string, any>;
  relationships: Record<string, any>;
  time_series?: Record<string, any>;
  findings: EDAFinding[];
  visualizations?: Record<string, any>;
}

export interface ChartPayload {
  chart_type: 'histogram' | 'boxplot' | 'bar_chart' | 'scatter_plot' | 'correlation_heatmap' | 'time_series_line';
  title: string;
  x_label?: string;
  y_label?: string;
  data: Record<string, any>;
}

export interface LeakageItem {
  feature: string;
  leakage_type: string;
  severity: 'CONFIRMED' | 'POTENTIAL';
  reason: string;
  evidence: Record<string, any>;
  recommendation: string;
}

export interface LeakageReport {
  has_leakage: boolean;
  confirmed_leakage_count: number;
  potential_leakage_count: number;
  items: LeakageItem[];
  overall_status?: 'PASS' | 'WARNING' | 'BLOCKED';
}

export interface MLPrepRequest {
  target_column: string;
  excluded_columns?: string[];
  split_strategy?: 'random' | 'stratified' | 'chronological' | 'grouped' | string;
  split_ratios?: { train: number; val: number; test: number };
  random_seed?: number;
  timestamp_column?: string;
  group_column?: string;
  transformations?: Record<string, any>;
}

export interface MLPrepResponse {
  status: string;
  dataset_id: string;
  preparation_id?: string;
  input_version_id: string;
  new_version_id: string;
  target_analysis: Record<string, any>;
  split_summary: Record<string, any>;
  exclusion_report: Record<string, any>;
  leakage_report: LeakageReport;
  distribution_analysis: Record<string, any>;
  artifacts: Record<string, any>;
  pipeline_manifest: Record<string, any>;
}

export interface PreparationConfig {
  source_dataset_id: string;
  source_version_id?: string;
  preparation_mode: 'ANALYTICS_READY' | 'ML_TRAINING' | 'ML_TESTING' | 'ML_INFERENCE';
  target_column?: string;
  feature_columns?: string[];
  excluded_columns?: string[];
  split_strategy?: string;
  split_ratios?: Record<string, number>;
  random_seed?: number;
  datetime_column?: string;
  group_column?: string;
  pipeline_id?: string;
  requested_transformations?: Record<string, any>;
  output_format?: 'csv' | 'parquet';
}

export interface ValidationCheckItem {
  check_id: string;
  name: string;
  status: 'PASS' | 'WARNING' | 'FAIL';
  message: string;
  evidence: Record<string, any>;
}

export interface ValidationReport {
  status: ReadinessStatus;
  is_valid: boolean;
  preparation_mode?: string;
  generated_at?: string;
  checks?: ValidationCheckItem[];
  checks_passed?: string[];
  checks_failed?: string[];
  failure_reasons?: string[];
  warnings?: any[];
  summary?: Record<string, any>;
}

export interface PreparationRecord {
  preparation_id: string;
  dataset_id: string;
  source_version_id: string;
  mode: string;
  status: ReadinessStatus;
  created_at: string;
  artifact_paths: Record<string, string>;
  artifacts?: ArtifactMetadata[];
}

export interface ArtifactMetadata {
  filename: string;
  artifact_type: 'json' | 'csv' | 'parquet' | 'python' | 'code' | 'text' | 'unsupported' | string;
  size_bytes: number;
  sha256?: string;
  preview_supported: boolean;
  preview_endpoint: string;
  download_endpoint: string;
}

export interface ArtifactPackageResponse {
  dataset_id: string;
  preparation_id: string;
  preparation_dir?: string;
  checksums: Record<string, string>;
  artifacts?: ArtifactMetadata[];
}

export interface ArtifactPreviewResponse {
  filename: string;
  artifact_type: 'json' | 'csv' | 'python' | 'code' | 'text' | 'unsupported' | string;
  mime_type?: string;
  size_bytes: number;
  total_rows?: number;
  total_columns?: number;
  columns?: string[];
  rows?: string[][];
  raw_preview_text?: string;
  offset?: number;
  limit?: number;
  is_partial?: boolean;
  total_lines?: number;
  content?: string;
  parsed_json?: any;
  language?: string;
  preview_supported: boolean;
  message?: string;
  error?: string;
}

