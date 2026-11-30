# DataForge — Complete Project Documentation

**Version:** `0.6.0` (Package / UI) · **Engine Version:** `0.1.0-phase1` (`phase: 6` reported by `/health`)  
**Tagline:** *Clean Data. Smarter Decisions.*  
**Stack:** Python · FastAPI · Pandas / NumPy / SciPy · Parquet · React 18 · TypeScript · Vite · Chart.js

---

## Table of Contents

1. [Project Vision & Core Principles](#1-project-vision--core-principles)
2. [Technology Stack & Dependencies](#2-technology-stack--dependencies)
3. [Repository Layout & Storage Architecture](#3-repository-layout--storage-architecture)
4. [High-Level Architecture & Data Flow](#4-high-level-architecture--data-flow)
5. [Backend Modules Deep Dive (Phases 1–5)](#5-backend-modules-deep-dive-phases-15)
   - [5.1 Configuration & Entrypoint](#51-configuration--entrypoint)
   - [5.2 Phase 1 — Ingestion, Profiling, Schema Intelligence & Quality Detection](#52-phase-1--ingestion-profiling-schema-intelligence--quality-detection)
   - [5.3 Phase 2 — Rule Engine, Plan Governance, Execution, Validation & Versioning](#53-phase-2--rule-engine-plan-governance-execution-validation--versioning)
   - [5.4 Phase 3 — ML Preparation, Leakage Detection & Reproducible Pipeline Engine](#54-phase-3--ml-preparation-leakage-detection--reproducible-pipeline-engine)
   - [5.5 Phase 4 — Exploratory Data Analysis (EDA) Engine](#55-phase-4--exploratory-data-analysis-eda-engine)
   - [5.6 Phase 5 — Final Dataset Preparation, Quality Contracts & Artifact Packaging Gate](#56-phase-5--final-dataset-preparation-quality-contracts--artifact-packaging-gate)
6. [Complete REST API Reference](#6-complete-rest-api-reference)
   - [6.1 Health & SPA Serving](#61-health--spa-serving)
   - [6.2 Ingestion & Profiling API (`/api`)](#62-ingestion--profiling-api-api)
   - [6.3 Cleaning, Audit & Lineage API (`/api/datasets`)](#63-cleaning-audit--lineage-api-apidatasets)
   - [6.4 ML Preparation & Leakage API (`/api/datasets`)](#64-ml-preparation--leakage-api-apidatasets)
   - [6.5 Exploratory Data Analysis API (`/api/datasets`)](#65-exploratory-data-analysis-api-apidatasets)
   - [6.6 Final Preparation & Artifact Packaging API (`/api/datasets`)](#66-final-preparation--artifact-packaging-api-apidatasets)
7. [Frontend Workstation Architecture (Phase 6)](#7-frontend-workstation-architecture-phase-6)
   - [7.1 Application Shell, Routing & Contexts](#71-application-shell-routing--contexts)
   - [7.2 Pages Reference](#72-pages-reference)
   - [7.3 Shared Components & Utilities](#73-shared-components--utilities)
8. [Setup, Configuration & Running](#8-setup-configuration--running)
9. [Testing & Verification Suite](#9-testing--verification-suite)
10. [Known Implementation Nuances & Design Guardrails](#10-known-implementation-nuances--design-guardrails)

---

## 1. Project Vision & Core Principles

**DataForge** is a deterministic, reproducible, explainable, validation-first automated data preparation and exploratory data analysis (EDA) platform. It converts raw tabular datasets into validated **analytics-ready tables** or **leakage-free machine learning datasets** paired with standalone reproducible Python preprocessing scripts and SHA-256 verified artifact manifests.

### Core Engineering Principles
1. **Data-first deterministic inspection:** All schema detection, quality checks, statistical tests, cleaning rules, and ML pipeline fittings are driven by programmatic inspection of the dataset rather than LLM guesswork.
2. **Evidence-backed transformation lifecycle:** Cleaning follows `Detection -> Evidence -> Decision -> Action -> Validation -> Audit Log`.
3. **Immutable raw data & complete-dataset-only version lineage:** Uploaded raw files are stored untouched as version `v1`. Cleaning creates new Parquet snapshots (`v2`, `v3`, ...) of complete datasets, whereas ML splits and preparation packages are stored under a separate `data/preparations/` namespace and never pollute dataset version lineage.
4. **Risk-tiered governance:** Actions are classified into `SAFE`, `REVIEW`, and `HIGH_RISK`. Optimistic concurrency (`plan_revision`) and SHA-256 canonical plan hashes (`canonical_plan_hash`) protect against stale or tampered execution requests.
5. **Strict leakage prevention & train-only fitting:** Targets are separated before feature processing; transformers (`MLImputer`, `CategoricalEncoder`, `NumericalScaler`, `DatetimeExtractor`, `FeatureEngineer`) fit exclusively on `X_train`; `ML_TESTING` verifies row-level split provenance via SHA-256 row IDs and strictly blocks refitting or full-dataset reuse.
6. **Reproducibility & post-write verification:** Generated `preprocessing_pipeline.py` scripts are executed via an automated equivalence check against `prepared_train`, and all exported files are reloaded from disk and SHA-256 verified before promotion.

---

## 2. Technology Stack & Dependencies

### Backend (`requirements.txt`)
| Package | Minimum Version | Role |
|---|---|---|
| `fastapi` | `>=0.100.0` | REST API framework, OpenAPI schema, static SPA hosting |
| `uvicorn` | `>=0.22.0` | ASGI server (`backend.main:app`) |
| `python-multipart` | `>=0.0.6` | Multipart file upload handling (`/api/upload`) |
| `pandas` | `>=2.0.0` | Tabular data manipulation, CSV/Excel/JSON/Parquet I/O |
| `numpy` | `>=1.24.0` | Numerical computation and array operations |
| `scipy` | `>=1.10.0` | Statistical tests (`pearsonr`, `spearmanr`, `f_oneway`, `chi2_contingency`, `shapiro`, `ttest_ind`, `mannwhitneyu`) and power transforms (`yeojohnson`, `boxcox`) |
| `openpyxl` | `>=3.1.0` | `.xlsx` Excel workbook ingestion |
| `pytest` | `>=7.3.0` | Unit, integration, and end-to-end test runner |
| `httpx` | `>=0.24.0` | FastAPI `TestClient` HTTP test transport |

### Frontend (`frontend/package.json`)
| Package | Version | Role |
|---|---|---|
| `react` / `react-dom` | `^18.2.0` | UI rendering |
| `typescript` | `^5.3.3` | Static typing aligned with backend Pydantic models |
| `vite` / `@vitejs/plugin-react` | `^5.1.4` / `^4.2.1` | Dev server (port `5173`, `/api` proxy) and production bundler (`frontend/dist`) |
| `react-router-dom` | `^7.18.3` | Client-side routing across 11 primary workstation views |
| `chart.js` / `react-chartjs-2` | `^4.4.1` / `^5.2.0` | Histograms, bar charts, scatter plots, time-series line charts |
| `lucide-react` | `^0.344.0` | Enterprise workstation iconography |
| `vitest` / `@testing-library/react` / `jsdom` | `^1.3.1` / `^14.2.1` / `^24.0.0` | Frontend unit and component tests |

### Root Orchestration (`package.json`)
| Script | Command | Purpose |
|---|---|---|
| `npm run dev` / `npm start` | `concurrently` uvicorn (port `8000`) + Vite (port `5173`) | Full-stack development mode |
| `npm run backend` | `python -m uvicorn backend.main:app --reload --port 8000` | Backend API server only |
| `npm run frontend` | `npm --prefix frontend run dev` | Vite frontend dev server only |
| `npm run build` | `npm --prefix frontend run build` (`tsc && vite build`) | Type-check and build `frontend/dist` |
| `npm run test` | `npm --prefix frontend run test` (`vitest run`) | Run frontend tests |

---

## 3. Repository Layout & Storage Architecture

### Source Tree
```text
DataForge/
├── Automated_Data_Preparation_Master_Agent_Prompt.md   # Master phase-gated build specification
├── Automated_Data_Preparation_Master_Agent_Prompt.docx
├── package.json                      # Root concurrently scripts
├── requirements.txt                  # Python backend dependencies
├── create_test_dataset.py            # Synthetic dataset generator (515 rows w/ nulls, outlier, leakage, 15 dups)
├── test_phase4_manual.py             # Manual HTTP test script for Phase 4 EDA API
├── test_phase5_manual.py             # Manual HTTP test script for Phase 5 Prep API
├── test_phase6_e2e.py                # Automated E2E pytest/script for Phase 6 workflow
├── audit_1035.py / find_1035.py / scratch_list_datasets.py  # Storage inspection utilities
│
├── backend/
│   ├── main.py                       # FastAPI app, CORS, routers, /health, SPA static serving
│   ├── config.py                     # ENGINE_VERSION, STORAGE_DIR, METADATA_DIR, upload limits
│   ├── api/
│   │   ├── upload.py                 # /api/upload, /api/datasets, /profile, /preview
│   │   ├── cleaning.py               # /plan, /plan/update, /clean, /audit-log, /lineage
│   │   ├── transformation.py         # /ml/leakage-check, /ml/prep, /ml/pipeline
│   │   ├── eda.py                    # /eda/analyze, /report, /findings, /correlations, /visualizations, /summary
│   │   └── prep.py                   # /prepare/plan, /prepare/execute, /preparations/* (manifest, validation, preview, download)
│   ├── ingestion/
│   │   ├── file_validator.py         # Extension, non-empty, size validation
│   │   └── reader.py                 # CSV encoding/delimiter detection, XLSX, JSON, duplicate header disambiguation
│   ├── profiling/
│   │   ├── schema_detector.py        # Multi-signal column classifier & normalized analysis DataFrame builder
│   │   └── profiler.py               # Dataset & per-type statistical profiling + JSON sanitization
│   ├── quality/
│   │   ├── missing.py                # Missing token normalization & missingness analysis
│   │   ├── duplicates.py             # Exact row duplicates & identifier duplicate key conflicts
│   │   ├── outliers.py               # IQR, Z-score, Modified Z-score (MAD)
│   │   └── validity.py               # Whitespace inconsistencies & domain-hint negative checks
│   ├── rules/
│   │   ├── models.py                 # PlanStatus, RiskLevel, ActionItem, PreparationPlan
│   │   ├── risk_matrix.py            # Risk tier & approval requirement lookup
│   │   └── rule_engine.py            # Deterministic cleaning plan builder & canonical SHA-256 hashing
│   ├── transformations/
│   │   ├── executor.py               # Atomic cleaning plan execution & audit log generation
│   │   ├── audit_log.py              # AuditLogEntry persistence
│   │   ├── datetime.py               # DatetimeExtractor (year, month, day, weekday, is_weekend)
│   │   ├── imputation.py             # MLImputer (mean, median, mode, constant)
│   │   ├── feature_engineering.py    # FeatureEngineer (ratio, difference, product, date_diff)
│   │   ├── encoding.py               # CategoricalEncoder (one_hot, ordinal, frequency)
│   │   └── scaling.py                # NumericalScaler (standard, minmax, robust)
│   ├── validation/
│   │   └── post_validator.py         # Post-cleaning row, schema, null-invariant validator
│   ├── versioning/
│   │   ├── models.py                 # DatasetVersionKind, DatasetVersion, LineageTree
│   │   └── manager.py                # Parquet versioning, lineage reconciliation, complete-dataset resolution
│   ├── ml/
│   │   ├── config.py                 # SplitStrategyEnum, TargetTypeEnum, SplitRatios, MLPrepRequest
│   │   ├── target_analyzer.py        # Target type detection & early (X, y) separation
│   │   ├── exclusion.py              # FeatureExclusionReport (all-null, constant, IDs, high-cardinality)
│   │   ├── leakage.py                # Target, post-outcome, proxy correlation, duplicate & cross-split checks
│   │   ├── splitting.py              # Random, stratified, chronological, grouped splitting
│   │   ├── imbalance.py              # Class distribution & imbalance ratio diagnostics
│   │   ├── provenance.py             # Stable SHA-256 row IDs & holdout partition verification
│   │   └── artifact_manager.py       # Persistence of Phase 3 splits, pipeline.json, and .py scripts
│   ├── pipeline/
│   │   ├── models.py                 # PipelineStep, PipelineManifest
│   │   ├── order.py                  # Enforced step order: selection -> datetime -> imputation -> FE -> encoding -> scaling
│   │   ├── builder.py                # PipelineStep assembly from config
│   │   ├── executor.py               # Train-only fitting & split transform
│   │   ├── lineage.py                # FeatureLineageTracker
│   │   └── exporter.py               # Pipeline manifest & standalone Python script generator
│   ├── eda/
│   │   ├── config.py                 # EDAConfig
│   │   ├── report.py                 # run_full_eda orchestrator & float sanitizer
│   │   ├── storage.py                # eda_report.json & visualizations.json persistence
│   │   ├── overview.py               # Dataset structural overview
│   │   ├── target_analysis.py        # Target summary & FDR-adjusted feature associations
│   │   ├── distributions.py          # Distribution shape classification
│   │   ├── numerical.py              # Numerical summary statistics & percentiles
│   │   ├── categorical.py            # Categorical frequencies & casing inconsistency detection
│   │   ├── missingness.py            # Row missingness histogram & Jaccard co-missingness
│   │   ├── outliers.py               # Continuous numerical outlier reporting
│   │   ├── correlations.py           # Pearson & Spearman matrices with BH FDR correction
│   │   ├── relationships.py          # Num-vs-Cat & Cat-vs-Cat tests with BH FDR
│   │   ├── group_analysis.py         # Group-by aggregations with N<5 small-group warnings
│   │   ├── time_series.py            # Datetime detection, gap regularity, period-over-period trends
│   │   ├── statistics.py             # Welch's t-test / Mann-Whitney U, Chi-Square, Cohen's d, Cramér's V, FDR
│   │   ├── findings.py               # Evidence-validated finding generator
│   │   └── visualization.py          # Pre-binned JSON chart payloads (histograms, boxplots, bars, scatter, heatmap)
│   └── prep/
│       ├── config.py                 # PreparationConfig, AnalyticsReadyQualityPolicy
│       ├── models.py                 # ReadinessStatus, PreparationWarning, ValidationReport, PreparationManifest
│       ├── storage.py                # data/plans & data/preparations directory helpers
│       ├── modes.py                  # ANALYTICS_READY, ML_TRAINING, ML_TESTING, ML_INFERENCE executors
│       ├── analytics_engine.py       # Analytics-Ready coercion, imputation, indicators, skew remediation
│       ├── target_protection.py      # Target presence check & separation
│       ├── feature_selection.py      # Feature resolution, lineage builder, inference schema compatibility
│       ├── leakage_gate.py           # Leakage gate wrapper (PASS / BLOCKED / NOT_APPLICABLE)
│       ├── pipeline_integration.py   # Train pipeline fitting, non-refitting transform, ML_TRAINING lookup
│       ├── quality.py                # Canonical raw input quality snapshot
│       ├── warnings.py               # Preparation warnings & skew reconciliation
│       ├── validation_gate.py        # Final validation gate & automated script equivalence check
│       ├── manifest.py               # PreparationManifest & transformations summary builder
│       └── packager.py               # Atomic .staging write, Gate G disk verification, SHA-256 checksums
│
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts                # Port 5173, proxies /api -> http://127.0.0.1:8000
│   └── src/
│       ├── main.tsx / App.tsx
│       ├── routing/routes.ts
│       ├── context/ (DatasetContext.tsx, ThemeContext.tsx)
│       ├── api/client.ts
│       ├── types/api.ts
│       ├── utils/schemaUtils.ts
│       ├── styles/theme.css
│       ├── components/
│       │   ├── layout/ (AppShell.tsx, Sidebar.tsx, TopBar.tsx)
│       │   ├── common/ (ConfirmationModal, ContextInspector, DataGrid, ErrorBoundary, ErrorMessage, Header, LoadingSpinner, NoDatasetSelected, PageHeader, StatMetric, StatusBadge, WorkflowStepper, WorkstationPanel)
│       │   ├── cleaning/EditCleaningPlanModal.tsx
│       │   ├── charts/ChartRenderer.tsx
│       │   └── artifacts/ (ArtifactList.tsx, ArtifactViewerModal.tsx)
│       ├── pages/ (DashboardPage, UploadPage, OverviewPage, QualityPage, CleaningReviewPage, EDADashboardPage, MLPrepPage, FinalPrepPage, ExportCenterPage, AuditTimelinePage, PrepHistoryPage, NotFoundPage)
│       └── __tests__/ (CleaningReviewPage.test.tsx, client.test.ts)
│
└── tests/
    ├── conftest.py
    ├── integration/ (7 test modules)
    └── unit/ (35 test modules)
```

### Runtime Persistence Directories
| Directory | Contents | Mutability |
|---|---|---|
| `storage/raw_datasets/` | `{dataset_id}_{original_filename}` | **Immutable** (never overwritten) |
| `storage/metadata/` | `{dataset_id}.json` (profile), `{dataset_id}_lineage.json`, `{dataset_id}_plan.json`, `{plan_id}.json`, `{dataset_id}_audit_log.json`, `{dataset_id}_{version_id}_pipeline.json` | Updated per lifecycle event |
| `backend/storage/versions/` | `{dataset_id}_{version_id}.parquet` (`v2`, `v3`, ...) | Append-only complete dataset snapshots |
| `data/eda/{dataset_id}/` | `eda_report.json`, `visualizations.json` | Regenerated per EDA run |
| `data/plans/` | `{plan_id}.json` | Phase 5 preparation plans |
| `data/preparations/{dataset_id}/{preparation_id}/` | `prepared_*.{csv,parquet}`, `pipeline.json` or `pipeline_reference.json`, `preprocessing_pipeline.py`, `dataset_manifest.json`, `validation_report.json`, `leakage_report.json`, `checksums.json` | Atomically promoted via `.staging` |

---

## 4. High-Level Architecture & Data Flow

```mermaid
flowchart TD
    Upload["POST /api/upload (CSV / XLSX / JSON)"] --> RawStore["Immutable Raw Store (v1)"]
    RawStore --> Profile["Profiler + Schema Intelligence + Quality Checks"]
    Profile --> Plan["POST /plan (Rule Engine + Risk Matrix)"]
    Plan --> Edit["POST /plan/update (Revision + Hash Sync)"]
    Edit --> Clean["POST /clean (Atomic Execution + Post-Validator)"]
    Clean --> Version["Parquet Version v2 (Complete Dataset Only)"]
    Clean -.->|"BackgroundTasks"| EDA["Phase 4 EDA Engine (eda_report.json + visualizations.json)"]
    Version --> MLPrep["Phase 3 ML Prep (/ml/prep) OR Phase 5 Gate (/prepare/plan & /execute)"]
    Version --> EDA
    MLPrep --> PrepPkg["data/preparations/{dataset_id}/{prep_id}/"]
    PrepPkg --> Artifacts["Splits + pipeline.json + preprocessing_pipeline.py + dataset_manifest.json + checksums.json"]
```

### Version Lineage vs. Preparation Artifacts
A strict architectural invariant enforced in `backend/versioning/manager.py` separates **dataset versions** from **preparation outputs**:
- **Dataset Versions (`v1`, `v2`, ...)** represent *complete datasets* only (`RAW_DATASET`, `COMPLETE_CLEANED_DATASET`). `reconcile_and_migrate_lineage()` automatically flags any legacy split or preparation artifact version as `INVALID_ARTIFACT_VERSION` and keeps `current_version_id` pointing to the latest valid complete dataset.
- **Preparation Packages (`prep_<12hex>`)** live in `data/preparations/{dataset_id}/{preparation_id}/`. Calling `/ml/prep` or `/prepare/execute` sets `new_version_id: null` and updates `tree.latest_preparation_id` without overwriting `current_version_id`.

---

## 5. Backend Modules Deep Dive (Phases 1–5)

### 5.1 Configuration & Entrypoint
- [backend/config.py](file:///c:/Users/mdtah/OneDrive/Desktop/Desktop%20Archive/DataForge/backend/config.py):
  - `ENGINE_VERSION = "0.1.0-phase1"`
  - `STORAGE_DIR = BASE_DIR / "storage" / "raw_datasets"`
  - `METADATA_DIR = BASE_DIR / "storage" / "metadata"`
  - `MAX_UPLOAD_SIZE_MB = 100`
  - `ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".json"}`
  - `LARGE_DATASET_ROW_THRESHOLD = 100000`
- [backend/main.py](file:///c:/Users/mdtah/OneDrive/Desktop/Desktop%20Archive/DataForge/backend/main.py):
  - Registers CORSMiddleware (`allow_origins=["*"]`) and all 5 API routers (`upload`, `cleaning`, `transformation`, `eda`, `prep`).
  - Exposes `GET /health` returning `{"status": "healthy", "engine_version": ENGINE_VERSION, "phase": 6}`.
  - Mounts `frontend/dist/assets` at `/assets` and provides a catch-all SPA fallback serving `frontend/dist/index.html` while blocking `/api`, `/health`, `..`, `passwd`, and `/etc` paths with HTTP `404`.

---

### 5.2 Phase 1 — Ingestion, Profiling, Schema Intelligence & Quality Detection

#### Ingestion (`backend/ingestion/`)
- **`file_validator.py` (`validate_file_metadata`)**: Rejects empty filenames (`EMPTY_FILENAME`), unsupported extensions (`UNSUPPORTED_FORMAT`), 0-byte files (`EMPTY_FILE`), and files `> 100 MB` (`FILE_TOO_LARGE`) with `FileValidationError` (mapped to HTTP `422`).
- **`reader.py` (`load_dataset`)**:
  - **CSV**: Detects encoding across `utf-8`, `utf-8-sig`, `latin1`, `cp1252` on the first 50,000 bytes; sniffs delimiters `[",", ";", "\t", "|"]` via `csv.Sniffer` with a line-count fallback heuristic. Reads with `on_bad_lines="error"` first, then falls back to `engine="python", on_bad_lines="skip"` (attaching an ingestion warning) or raises `MALFORMED_CSV`.
  - **XLSX**: Loads workbook via `pd.ExcelFile`, records `sheet_names`, reads sheet `0`.
  - **JSON**: Parses UTF-8 JSON list of objects or columnar dictionary (`UNSUPPORTED_JSON_STRUCTURE` otherwise).
  - **Header & Empty Checks**: Rejects 0-column empty datasets (`EMPTY_DATASET`), records `original_headers`, detects duplicate column headers, and disambiguates duplicate names in the DataFrame as `{col}_{i}`.

#### Schema Intelligence (`backend/profiling/schema_detector.py`)
`classify_column(series, col_name)` classifies each column using multi-signal inspection (dtype, normalized missingness, uniqueness ratio, numeric coercibility, datetime parse rate, string length, and name hints):
1. **Constant (`constant`)**: 0 non-null values (`normalized_dtype: "null"`) or `unique_count == 1`.
2. **Boolean (`boolean`)**: Values subset of `{"true","false"}`, `{"t","f"}`, `{"yes","no"}`, `{"y","n"}`, `{"0","1"}` (confidence `0.95` with name hints `is_*`, `has_*`, `flag_*`, `*_flag`, `active`, else `0.85`).
3. **Identifier (`identifier`)**: Column name matches `id`, `uuid`, `guid`, `pk`, `key` (exact or `*_id`, etc.) OR string/object with `uniqueness_ratio >= 0.9`, `total_rows > 10`, and `valid_num_ratio < 0.90`.
4. **Datetime (`datetime`)**: Native `datetime64` dtype, or non-numeric strings with `>= 80%` parse success rate across a 200-row sample (`is_ambiguous = True` if `< 95%`).
5. **Ordinal (`ordinal`)**: Values subset of known ordinal scales (`low/medium/high`, `small/medium/large`, `poor/fair/good/excellent`, `bad/neutral/good`, `1st/2nd/3rd`); flagged `is_ambiguous = True`.
6. **Numerical (`numerical`)**: Native numeric or string-coercible (`valid_num_ratio >= 0.90`). Assigns `feature_role`: `binary` (`unique_count == 2`), `discrete_numeric` (`unique_count <= 10` and `uniqueness_ratio < 0.5`, marked ambiguous), or `continuous_numeric`.
7. **Text (`text`)**: Average string length `> 100` or max length `> 250`.
8. **High-Cardinality (`high-cardinality`)**: `uniqueness_ratio > 0.6` and `total_rows > 50` (marked ambiguous).
9. **Categorical (`categorical`)**: Fallback for discrete strings (`binary` if `unique_count == 2`, else `categorical`).

`get_normalized_analysis_dataframe(df, schema_info)` provides a canonical normalized DataFrame (missing tokens mapped to `np.nan`, numeric-coercible strings converted to numeric, datetimes parsed) to prevent schema drift across engines.

#### Profiler (`backend/profiling/profiler.py`)
`profile_dataset(df, ingestion_metadata)` produces:
- `dataset_metadata`, `is_large_dataset` (`total_rows > 100000`),
- `dataset_summary` (rows, columns, memory footprint bytes, total/missing cells & percentage, duplicate rows count, `ambiguous_columns_count`, `type_summary`),
- `schema_intelligence`,
- `column_profiles` (type-specific stats: numerical `min/max/mean/median/std/variance/q25/q75/iqr/skewness/kurtosis/zero_count/negative_count`; categorical `top_values` top 10 and `rare_categories_count` `<5%`; datetime `min_date/max_date/future_dates_count`; text `avg/min/max_length/empty_strings_count`),
- `missingness_summary`.

#### Quality Detectors (`backend/quality/`)
- **`missing.py`**: `DEFAULT_MISSING_TOKENS = {"", " ", "na", "n/a", "null", "none", "?", "nan", "missing"}`. `normalize_missing_series()` / `normalize_missing_values()` convert whitespace and tokens to `np.nan`; `analyze_missingness()` reports per-column counts, rates, and `is_identifier`.
- **`duplicates.py` (`analyze_duplicates`)**: Counts exact duplicate rows (`keep="first"`) and inspects identifier columns for duplicate keys, checking whether duplicate keys have conflicting values in other columns (`has_column_conflicts`).
- **`outliers.py` (`analyze_outliers`)**: Evaluates continuous numerical non-ID columns (`unique_count > 2`, excluding boolean/binary/identifier/group_id/datetime/constant/categorical/text) using **IQR** (`[Q25 - 1.5*IQR, Q75 + 1.5*IQR]`), **Z-Score** (`|z| > 3.0`), and **Modified Z-Score / MAD** (`0.6745 * |x - median| / MAD > 3.5`). Marks `is_statistically_unreliable = True` when `N < 15`.
- **`validity.py` (`analyze_validity`)**: Detects leading/trailing whitespace in categorical/text/identifier columns and negative values in positive-domain columns (`age`, `price`, `count`, `cost`, `quantity`, `amount`).

---

### 5.3 Phase 2 — Rule Engine, Plan Governance, Execution, Validation & Versioning

#### Rule Models & Risk Matrix (`backend/rules/`)
- **Plan Lifecycle (`PlanStatus`)**: `DRAFT`, `UNMODIFIED`, `MODIFIED_UNSAVED`, `SAVED_REGENERATED`, `EXECUTED`, `FAILED`.
- **Risk Tiers (`RiskLevel`)**: `SAFE`, `REVIEW`, `HIGH_RISK` (via `get_operation_risk` in `risk_matrix.py`):
  - `trim_whitespace`, `remove_exact_duplicates` → `SAFE`, `requires_approval=False`
  - Imputations (`median`, `mean`, `mode`, `constant`):
    - On identifier → `HIGH_RISK`, `requires_approval=True`
    - `missing_rate <= 0.10` → `SAFE`, `requires_approval=False`
    - `0.10 < missing_rate <= 0.50` → `REVIEW`, `requires_approval=True`
    - `missing_rate > 0.50` → `HIGH_RISK`, `requires_approval=True`
  - `flag_duplicate_keys`, `flag_outliers` → `REVIEW`, `requires_approval=True`
  - `drop_column`, `drop_rows_invalid`, `clip_outliers`, `delete_duplicate_keys` → `HIGH_RISK`, `requires_approval=True`
- **Rule Engine (`rule_engine.py`)**: `build_preparation_plan` generates deterministic `ActionItem`s:
  - `RULE_EXACT_DUPLICATES_REMOVE` (`remove_exact_duplicates`)
  - `RULE_DUPLICATE_KEY_FLAG` (`flag_duplicate_keys`, flag-only)
  - `RULE_IDENTIFIER_MISSING_FLAG` (`flag_missing_identifier`, flag-only)
  - `RULE_HIGH_MISSING_DROP_COLUMN` (`drop_column` when `missing_rate > 0.50`)
  - `RULE_NUMERICAL_MISSING_MEDIAN_IMPUTATION` (`|skew| > 1.0`) or `MEAN_IMPUTATION` (`|skew| <= 1.0`)
  - `RULE_CATEGORICAL_MISSING_MODE` (`mode_imputation`)
  - `RULE_WHITESPACE_TRIM` (`trim_whitespace`)
  - `RULE_OUTLIER_FLAG_REVIEW` (`flag_outliers`, flag-only)
- **Canonical Plan Hashing**: `generate_plan_hash(actions, revision)` normalizes floats/ints/dicts/lists (ignoring UI-only keys like `ui_metadata`, `display_label`, `expanded`, `css_class`, `ui_id`) so JS/JSON roundtrips produce identical SHA-256 hashes.

#### Plan Governance, Atomic Execution & Post-Validation (`backend/api/cleaning.py`, `backend/transformations/executor.py`, `backend/validation/post_validator.py`)
1. **Stale Plan Protection**: Updating (`/plan/update`) or executing (`/clean`) with `submitted_plan_revision < stored_plan.plan_revision` returns HTTP `409 Conflict` with `error_code: "STALE_CLEANING_PLAN"`.
2. **Hash Integrity & Idempotency**: Validates `canonical_plan_hash` and `source_version_id` against the lineage tree. Re-executing an `EXECUTED` plan with `plan_id` returns the cached success response idempotently.
3. **Supported Cleaning Operators (`apply_single_action`)**: `remove_exact_duplicates`, `median_imputation` / `mean_imputation` / `mode_imputation` / `constant_imputation` / `custom_imputation`, `cap_outliers` (IQR clipping), `trim_whitespace`, `drop_column`, and non-mutating flag actions (`flag_duplicate_keys`, `flag_missing_identifier`, `flag_outliers`).
4. **Post-Transformation Validation (`validate_post_transformation`)**: Verifies expected row count delta, ensures no unexpected columns were dropped, asserts zero remaining nulls in imputed columns, and guarantees zero new nulls introduced into untouched columns.
5. **Versioning & Audit Logging**: Commits a Parquet snapshot (`backend/storage/versions/{dataset_id}_v{n}.parquet`) via `add_dataset_version`, appends an `AuditLogEntry` to `storage/metadata/{dataset_id}_audit_log.json`, and schedules background Phase 4 EDA on the new version via FastAPI `BackgroundTasks`.

---

### 5.4 Phase 3 — ML Preparation, Leakage Detection & Reproducible Pipeline Engine

#### Configuration & Target Analysis (`backend/ml/config.py`, `target_analyzer.py`)
- **Split strategies (`SplitStrategyEnum`)**: `random`, `stratified`, `chronological`, `grouped`.
- **Target types (`TargetTypeEnum`)**: `binary_classification`, `multiclass_classification`, `regression`, `datetime_target`.
- **`SplitRatios`**: Defaults to `train=0.7`, `val=0.15`, `test=0.15` (validated to sum to `1.0`).
- **`separate_features_and_target`**: Isolates `X` and `y` before any feature analysis or pipeline transformation.

#### Feature Exclusion & Leakage Detection (`backend/ml/exclusion.py`, `leakage.py`)
- **Automatic Exclusions (`analyze_feature_exclusions`)**:
  1. User-specified `excluded_columns` (`RULE_USER_EXCLUSION`)
  2. 100% null columns (`RULE_EXCLUDE_ALL_NULL`)
  3. Constant (`unique == 1`, `RULE_EXCLUDE_CONSTANT`) or near-constant (`top_val_ratio >= 0.99` and `N >= 100`, `RULE_EXCLUDE_NEAR_CONSTANT`)
  4. Schema or name-hinted identifiers (`id`, `uuid`, `key`, `email`, `ssn`, `hash`, `guid`, `pk` -> `RULE_EXCLUDE_IDENTIFIER`)
  5. High-cardinality non-numeric categoricals (`n_unique > 100` or `uniq_ratio > 0.2` with `N > 50`, `RULE_EXCLUDE_HIGH_CARDINALITY`; preserves `>= 0.90` numeric-coercible strings)
- **Leakage Scanner (`detect_leakage`)**:
  - Exact match to target `y` → `TARGET_LEAKAGE` / `CONFIRMED_LEAKAGE`
  - Post-outcome name hints (`discharge_date`, `discharge`, `settlement`, `refund`, `final_status`, `exit_date`, `completion_date`, `post_action`, `outcome_reason`, `payout`) → `POST_OUTCOME_FEATURE` / `POTENTIAL_LEAKAGE`
  - Correlation vs target: `|r| >= 0.999` → `TARGET_LEAKAGE` (`CONFIRMED_LEAKAGE`); `0.95 <= |r| < 0.999` → `HIGH_CORRELATION_PROXY` (`POTENTIAL_LEAKAGE`)
  - Exact duplicate numeric columns → `REDUNDANT_DUPLICATE` (`REDUNDANT_FEATURE`)
  - `check_cross_split_contamination(train_df, test_df)` checks tuple-level row overlap across splits.

#### Splitting, Imbalance & Row Provenance (`backend/ml/splitting.py`, `imbalance.py`, `provenance.py`)
- **Splitting**: Enforces `N >= 5`, rejects splits leaving an empty test set or 100% train set, enforces `>= 2` samples per class for `stratified`, parses timestamps for `chronological` (recording `time_periods`), and asserts zero entity overlap between train/val/test groups for `grouped`.
- **Imbalance (`analyze_target_imbalance`)**: Flags `is_imbalanced = True` when majority-to-minority class ratio `>= 3.0` on `y_train`.
- **Row Provenance (`provenance.py`)**: Generates deterministic row IDs (`pk_{dataset_id}_{id}` if primary key exists, else `rid_{row_index}_{sha256[:16]}` via `SHA256_POSITION_CONTENT_V1`), computes `source_dataset_content_hash`, `partition_membership_hash`, and `split_hash`. `verify_and_resolve_test_split()` enforces disjoint train/test evaluations during `ML_TESTING` (blocking 100% train overlap or unverified full-dataset reuse, or cleanly isolating the held-out test slice if it matches `stored_test_ids` exactly).

#### Pipeline Assembly, Operators & Code Export (`backend/pipeline/`, `backend/transformations/`)
Mandatory step sequence enforced by `backend/pipeline/order.py`:
`selection` → `datetime` → `imputation` → `feature_engineering` → `encoding` → `scaling`

- **`DatetimeExtractor`**: Extracts `{col}_year`, `_month`, `_day`, `_weekday`, `_is_weekend` and drops the raw column.
- **`MLImputer`**: Fits `mean`, `median`, `mode`, or `constant` (`0.0` / `"missing"`) on `X_train` only (auto-detecting `>= 0.90` numeric-coercible strings and normalizing missing tokens).
- **`FeatureEngineer`**: Computes `ratio`, `difference`, `product`, and `date_diff` (`days` / `hours`) and records dependencies in `FeatureLineageTracker`.
- **`CategoricalEncoder`**: Canonicalizes category strings (`0.0` → `0`) and fits `one_hot` (drops original column), `ordinal` (unseen → `-1`), or `frequency` (unseen → `0.0`) on `X_train`.
- **`NumericalScaler`**: Fits `standard` (z-score), `minmax`, or `robust` (median/IQR) on `X_train`, skipping constant columns and unconfigured binary columns.
- **`exporter.py`**: Generates `pipeline.json` (`PipelineManifest`) and standalone executable `preprocessing_pipeline.py` with hardcoded `FITTED_PARAMETERS` and a `preprocess_dataset(df)` CLI/library entrypoint.

---

### 5.5 Phase 4 — Exploratory Data Analysis (EDA) Engine

`run_full_eda()` in `backend/eda/report.py` operates on an isolated shallow copy (`df.copy()`), producing `data/eda/{dataset_id}/eda_report.json` and `visualizations.json`:
- **Overview & Schema (`overview.py`)**: Row/col counts, memory footprint, duplicate row count, missingness rate, dtype breakdown, per-column summaries.
- **Target Analysis (`target_analysis.py`)**: Automatically selects ANOVA F-Test/Point-Biserial, Chi-Square + Cramér's V, or Pearson correlation depending on target and feature types, excludes identifiers, and applies Benjamini-Hochberg FDR correction.
- **Distributions (`distributions.py`)**: Deterministic precedence classification: `INSUFFICIENT_DATA` (`n < 5`) → `NEAR_CONSTANT` (`top_ratio >= 0.99`) → `ZERO_INFLATED` (`zero_ratio >= 0.30`) → `HEAVY_TAILED` (`kurtosis > 3.0`) → `POSITIVELY_SKEWED` (`skew > 1.0`) → `NEGATIVELY_SKEWED` (`skew < -1.0`) → `SYMMETRIC`.
- **Numerical & Categorical (`numerical.py`, `categorical.py`)**: Full descriptive stats + percentiles (`p_5`..`p_95`); frequency tables, rare categories (`< 1%`), and casing/whitespace variant detection (`CasingInconsistency`).
- **Missingness & Outliers (`missingness.py`, `outliers.py`)**: Row-level missingness histograms, Jaccard co-missingness pairs (`>= 0.2`), and continuous-feature IQR/Z-score summaries.
- **Correlations & Relationships (`correlations.py`, `relationships.py`)**: Pearson & Spearman matrices (capped at top 50 highest-variance numerical columns, excluding IDs/booleans/datetimes/constants) + BH FDR adjustment; Num-vs-Cat (Welch's t-test or Mann-Whitney U via Shapiro-Wilk check for 2 groups, One-Way ANOVA + Eta-squared for >2 groups) and Cat-vs-Cat (Chi-Square + Cramér's V) + BH FDR.
- **Group & Time-Series (`group_analysis.py`, `time_series.py`)**: Categorical-to-numerical group summaries (up to 20 pairs, `N < 5` small-group warnings); auto-detected datetime sampling regularity and first-half vs second-half `UPWARD`/`DOWNWARD`/`STABLE` trends.
- **Findings (`findings.py`)**: Generates rule-tagged findings (`RULE_MISSINGNESS_HIGH`, `RULE_COLUMN_MISSINGNESS_SEVERE`, `RULE_TARGET_IMBALANCE`, `RULE_TARGET_SKEW`, `RULE_MULTICOLLINEARITY_HIGH`, `RULE_FEATURE_TARGET_ASSOC`, `RULE_OUTLIERS_HIGH`, `RULE_CASING_INCONSISTENCY`, `RULE_CARDINALITY_HIGH`) using non-causal language.
- **Visualizations (`visualization.py`)**: Subsamples to `<= 5000` rows (`seed=42`) to build JSON payloads for histograms (20 bins), boxplots, top-15 bar charts (with `OTHER`), scatter plots (up to 2000 points), and correlation heatmaps.

---

### 5.6 Phase 5 — Final Dataset Preparation, Quality Contracts & Artifact Packaging Gate

#### Modes (`backend/prep/modes.py`, `config.py`, `models.py`)
1. **`ANALYTICS_READY` (`analytics_engine.py`)**:
   - Normalizes missing tokens and runs target leakage gate if a target is configured.
   - **Coercion pass**: Converts object/string columns with `>= 95%` numeric coercibility to `int`/`float` (`dtype_correction_events`).
   - **Missingness remediation**: Creates `{col}_was_missing` indicators when missingness `>= 15%`; fills numeric columns with `median`, datetime with `ffill`/`bfill`, categorical with `mode` (or `"Missing"`). Refuses to fabricate missing identifier or target values (sets `REVIEW_REQUIRED`).
   - **Skewness remediation**: For non-exempt continuous columns with `|skew| > 2.0`, tests `yeo_johnson` and direction-aware candidates (`log1p`/`sqrt` for right-skew; `reflect_log1p` for left-skew). Accepts a transform only if it strictly reduces `|skew|`, creating a collision-safe derived column (e.g., `{col}_yeo_johnson`) while preserving the original column.
   - **Post-remediation disk loop (`api/prep.py`)**: Reloads exported CSV from disk, re-normalizes missing tokens, and confirms completeness against `AnalyticsReadyQualityPolicy`.
2. **`ML_TRAINING`**: Separates target → checks leakage gate → splits train/val/test → records durable `split_provenance` → fits pipeline on `X_train` only → builds `feature_lineage`.
3. **`ML_TESTING`**: Resolves the latest matching `ML_TRAINING` artifact (`resolve_ml_training_pipeline`) → validates split provenance (`verify_and_resolve_test_split`) → checks raw schema compatibility → transforms without refitting (`transform_dataset_with_fitted_pipeline`).
4. **`ML_INFERENCE`**: Resolves `ML_TRAINING` pipeline → validates raw schema compatibility → transforms unlabeled batch without refitting.

#### Validation Gate & Equivalence Verification (`backend/prep/validation_gate.py`)
`execute_final_validation_gate()` evaluates:
- Split provenance & pipeline resolution (`ML_TESTING`)
- Feature & target schema integrity against manifest (including compatible dtype verification)
- Target leakage block check
- Row conservation (`source_row_count - removed_row_count == prepared_rows`)
- Fitted parameters presence (`ML_TRAINING`)
- **Automated Pipeline Script Equivalence Check (`verify_pipeline_script_equivalence`)**: Executes the generated `preprocessing_pipeline.py` via `exec()` on raw data and asserts identical columns, row counts, and values within `rtol=1e-3, atol=1e-3` against `prepared_train`.
- Split schema consistency across `train`/`val`/`test`
- Analytics-Ready quality contract gates (zero unresolved missingness by default, zero uncoerced numeric-shaped object columns, zero unresolved heavy skew).

Assigns `ReadinessStatus`: `READY`, `READY_WITH_WARNINGS`, `REVIEW_REQUIRED`, `BLOCKED`, or `FAILED_VALIDATION`.

#### Atomic Packaging (`backend/prep/packager.py`)
Writes all artifacts into `.staging/` inside `data/preparations/{dataset_id}/{preparation_id}/`, reloads exported CSV/Parquet splits to verify row/column counts (and 0 missing cells for `ANALYTICS_READY`), computes SHA-256 checksums (`checksums.json`), verifies identity consistency across `dataset_manifest.json`, `validation_report.json`, and `pipeline.json`, and atomically moves staged files into the final directory.

---

## 6. Complete REST API Reference

### 6.1 Health & SPA Serving
| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "healthy", "engine_version": "0.1.0-phase1", "phase": 6}` |
| `GET` | `/{full_path:path}` | Production SPA fallback serving `frontend/dist/index.html` (404 for `/api/*`, `/health`, traversal) |

### 6.2 Ingestion & Profiling API (`/api`)
| Method | Path | Parameters / Body | Response / Notes |
|---|---|---|---|
| `POST` | `/api/upload` | Multipart `file` (`.csv`, `.xlsx`, `.json`, max 100MB) | Stores immutable raw file, initializes `v1` lineage, profiles dataset, persists `storage/metadata/{dataset_id}.json`. `422` on validation/parse error. |
| `GET` | `/api/datasets` | — | Lists ingested dataset summaries sorted by `ingestion_timestamp` descending. |
| `GET` | `/api/datasets/{dataset_id}` | Path: `dataset_id` | Returns full saved profile JSON (`404` if missing). |
| `GET` | `/api/datasets/{dataset_id}/preview` | Query: `limit=10`, `version_id` (optional) | Returns first `limit` rows, `total_rows`, and `columns` for specified or latest complete version. |

### 6.3 Cleaning, Audit & Lineage API (`/api/datasets`)
| Method | Path | Parameters / Body | Response / Notes |
|---|---|---|---|
| `POST` | `/api/datasets/{dataset_id}/plan` | Query: `version_id` (optional) | Runs rule engine & saves server-side plan (`{dataset_id}_plan.json` & `{plan_id}.json`). |
| `POST` | `/api/datasets/{dataset_id}/plan/update` | Body: `UpdatePlanRequest` (`plan_id`, `canonical_actions`, `selected_action_ids`, `submitted_plan_revision`) | Updates actions/selections, increments `plan_revision`, recomputes hashes, sets status `SAVED_REGENERATED`. `409` if stale revision. |
| `POST` | `/api/datasets/{dataset_id}/clean` | Body: `CleanRequest` (`plan_id`, `approved_plan`, `approved_action_ids`, `submitted_plan_revision`) | Validates revision/hash/lineage, executes actions atomically, post-validates, commits new Parquet version (`v2`, ...), appends audit log, triggers background EDA. |
| `GET` | `/api/datasets/{dataset_id}/audit-log` | Path: `dataset_id` | Returns `{dataset_id, audit_logs}` from `{dataset_id}_audit_log.json`. |
| `GET` | `/api/datasets/{dataset_id}/lineage` | Path: `dataset_id` | Returns reconciled `LineageTree` JSON (`404` if missing). |

### 6.4 ML Preparation & Leakage API (`/api/datasets`)
| Method | Path | Parameters / Body | Response / Notes |
|---|---|---|---|
| `POST` | `/api/datasets/{dataset_id}/ml/leakage-check` | Query: `target_column` (required), `version_id` | Runs `detect_leakage(X, y)` and returns `LeakageReport`. |
| `POST` | `/api/datasets/{dataset_id}/ml/prep` | Query: `version_id`; Body: `MLPrepRequest` | Runs target analysis, feature exclusion, leakage scan, split, train-only pipeline fit, imbalance check, manifest & script export into `data/preparations/`. |
| `GET` | `/api/datasets/{dataset_id}/ml/pipeline` | Query: `version_id` | Returns latest `{dataset_id}_*_pipeline.json` manifest (`404` if none). |

### 6.5 Exploratory Data Analysis API (`/api/datasets`)
| Method | Path | Parameters / Body | Response / Notes |
|---|---|---|---|
| `POST` | `/api/datasets/{dataset_id}/eda/analyze` | Body: `AnalyzeRequest` (`target_column`, `version_id`) | Runs `run_full_eda` on complete dataset version and saves `eda_report.json` + `visualizations.json`. |
| `GET` | `/api/datasets/{dataset_id}/eda/report` | Path: `dataset_id` | Returns cached `eda_report.json`. |
| `GET` | `/api/datasets/{dataset_id}/eda/findings` | Query: `severity` (optional: `HIGH`/`MEDIUM`/`LOW`/`INFO`) | Returns filtered findings list. |
| `GET` | `/api/datasets/{dataset_id}/eda/correlations` | Path: `dataset_id` | Returns Pearson & Spearman matrices and strong correlations. |
| `GET` | `/api/datasets/{dataset_id}/eda/visualizations` | Path: `dataset_id` | Returns pre-binned chart JSON payloads (`visualizations.json`). |
| `GET` | `/api/datasets/{dataset_id}/eda/summary` | Path: `dataset_id` | Returns overview metrics, missingness %, finding counts, and top 5 high-severity findings. |

### 6.6 Final Preparation & Artifact Packaging API (`/api/datasets`)
| Method | Path | Parameters / Body | Response / Notes |
|---|---|---|---|
| `POST` | `/api/datasets/{dataset_id}/prepare/plan` | Body: `PreparationConfig` | Generates deterministic `plan_{sha256[:12]}` saved in `data/plans/`. |
| `POST` | `/api/datasets/{dataset_id}/prepare/execute` | Body: `{ "plan_id": "..." }` | Executes `ANALYTICS_READY`, `ML_TRAINING`, `ML_TESTING`, or `ML_INFERENCE`, runs validation gate + disk checks, packages artifacts & checksums. |
| `GET` | `/api/datasets/{dataset_id}/preparations` | Path: `dataset_id` | Lists all preparation runs in `data/preparations/{dataset_id}/`. |
| `GET` | `/api/datasets/{dataset_id}/preparations/{preparation_id}/manifest` | Path: `dataset_id`, `preparation_id` | Returns `dataset_manifest.json`. |
| `GET` | `/api/datasets/{dataset_id}/preparations/{preparation_id}/validation` | Path: `dataset_id`, `preparation_id` | Returns `validation_report.json`. |
| `GET` | `/api/datasets/{dataset_id}/preparations/{preparation_id}/artifacts` | Path: `dataset_id`, `preparation_id` | Returns `checksums.json` and artifact metadata (`preview_endpoint`, `download_endpoint`, `size_bytes`, `sha256`). |
| `GET` | `/api/datasets/{dataset_id}/preparations/{preparation_id}/preview/{filename}` | Query: `offset=0`, `limit=100` (max `1000`) | Safe in-app preview for JSON, CSV, Parquet, Python/code, and text/markdown (enforces `is_relative_to` path traversal protection). |
| `GET` | `/api/datasets/{dataset_id}/preparations/{preparation_id}/download/{filename}` | Path: `dataset_id`, `preparation_id`, `filename` | Safe `FileResponse` download with path-traversal protection and extension fallback. |

---

## 7. Frontend Workstation Architecture (Phase 6)

### 7.1 Application Shell, Routing & Contexts
- **Contexts**:
  - `DatasetContext` ([DatasetContext.tsx](file:///c:/Users/mdtah/OneDrive/Desktop/Desktop%20Archive/DataForge/frontend/src/context/DatasetContext.tsx)): Manages `datasetId` (persisted in `localStorage` under `dataforge_active_dataset_id`), `currentVersionId`, `selectedVersionId`, `edaVersionId`, `profile`, and `availableVersions` (filtered to complete valid versions).
  - `ThemeContext` ([ThemeContext.tsx](file:///c:/Users/mdtah/OneDrive/Desktop/Desktop%20Archive/DataForge/frontend/src/context/ThemeContext.tsx)): Manages `dark` / `light` theme (`data-theme` attribute, persisted in `localStorage` as `dataforge_theme`).
- **Layout (`AppShell`, `TopBar`, `Sidebar`)**:
  - `TopBar`: Global `Ctrl+K` / `Cmd+K` workstation quick-search dropdown and active dataset badge.
  - `Sidebar`: Organized into 4 navigation sections (`WORKSPACE`, `ACTIVE DATASET`, `ANALYSIS & PREP`, `GOVERNANCE`), automatically disabling dataset-dependent routes when no dataset is active.
  - `ErrorBoundary`: Catches render errors with retry/dashboard recovery and dev stack diagnostics.

### 7.2 Pages Reference
| Route | Alias Redirects | Page Component | Purpose & Key Features |
|---|---|---|---|
| `/dashboard` | `/` | `DashboardPage` | Active dataset metrics, computed health score, leakage gate status, 4 quick-launch module cards, or upload prompt |
| `/ingest` | `/upload` | `UploadPage` | Drag-and-drop / file picker upload with XHR progress bar (`UploadProgressEvent`), redirects to `/overview` |
| `/overview` | — | `OverviewPage` | Dataset summary cards, schema roles table with target/ID/datetime badges, `ContextInspector`, 15-row `DataGrid` preview |
| `/quality` | — | `QualityPage` | Overall missingness, exact duplicate row warning panel, per-column quality audit table with severity badges |
| `/cleaning` | `/clean` | `CleaningReviewPage` | 4-step `WorkflowStepper`, risk filter pills (`All`, `SAFE`, `REVIEW`, `HIGH_RISK`), `EditCleaningPlanModal`, `ConfirmationModal` for non-SAFE actions, stale-plan conflict reconciliation, circular Data Quality Score gauge, execution log |
| `/eda` | — | `EDADashboardPage` | Target selector, stale-version banner, 4 tabs: Validated Findings (with `ContextInspector`), Distributions & Charts, Correlations & Heatmap, Target Associations |
| `/ml-preparation` | `/ml-prep` | `MLPrepPage` | Real-time leakage gate banner (`PASS`/`WARNING`/`BLOCKED`), target & split strategy configuration, manual feature exclusion table, fitted package `ArtifactList` |
| `/prep-gate` | `/final-prep` | `FinalPrepPage` | 3-step wizard (`Plan & Config` → `Review & Approve` → `Validate & Export`) for all 4 preparation modes (`ML_TRAINING`, `ANALYTICS_READY`, `ML_TESTING`, `ML_INFERENCE`) with validation diagnostics |
| `/exports` | `/export` | `ExportCenterPage` | Preparation package selector + `ArtifactList` for inspecting, copying, and downloading outputs |
| `/audit` | `/lineage` | `AuditTimelinePage` | Complete dataset version tree, ML preparation runs table, and cleaning audit event log |
| `/history` | — | `PrepHistoryPage` | Immutable catalog of preparation runs with source version, mode, readiness status, and file counts |
| `*` | — | `NotFoundPage` | 404 workstation fallback |

### 7.3 Shared Components & Utilities
- `ChartRenderer` ([ChartRenderer.tsx](file:///c:/Users/mdtah/OneDrive/Desktop/Desktop%20Archive/DataForge/frontend/src/components/charts/ChartRenderer.tsx)): Renders Chart.js `Bar` (histograms, categorical bars), `Scatter`, and `Line` charts, plus a custom color-scaled HTML table for correlation heatmaps and a custom SVG 5-number summary diagram for boxplots.
- `ArtifactList` & `ArtifactViewerModal`: Displays SHA-256 checksums and file sizes; supports in-app paginated CSV/Parquet table preview with search, collapsible JSON tree viewer, line-numbered Python/code viewer, clipboard copy, and direct download.
- `DataGrid`: Searchable, paginated preview table with explicit `null` styling.
- `schemaUtils.ts`: Normalizes column name and role extraction across varying profile JSON shapes.

---

## 8. Setup, Configuration & Running

### Prerequisites
- Python `>=3.10` (with `pip`)
- Node.js `>=18` (with `npm`)

### Installation
```bash
# 1. Install Python backend dependencies
pip install -r requirements.txt

# 2. Install root concurrency runner & frontend dependencies
npm install
npm --prefix frontend install
```

### Running in Development Mode (Dual Server)
```bash
# Starts FastAPI on http://127.0.0.1:8000 and Vite on http://localhost:5173 (proxying /api -> :8000)
npm run dev
```
Open `http://localhost:5173` in a browser (and `http://127.0.0.1:8000/docs` for Swagger OpenAPI UI).

### Running in Production Mode (Single FastAPI Server)
```bash
# 1. Build the React frontend into frontend/dist/
npm run build

# 2. Start FastAPI (serves API + static SPA)
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

---

## 9. Testing & Verification Suite

### Backend Test Suite (`pytest`)
`pytest --collect-only -q` discovers **207 tests** across:
- **Integration Tests (`tests/integration/` — 7 files)**:
  - `test_api_upload.py`, `test_api_edge_cases.py`
  - `test_phase2_cleaning_api.py`, `test_phase2_audit_suite.py`
  - `test_phase3_ml_prep_api.py`
  - `test_phase4_eda_api.py`
  - `test_phase5_prep_api.py`
- **Unit Tests (`tests/unit/` — 35 files)**:
  - Ingestion & Profiling: `test_validator.py`, `test_reader.py`, `test_profiler.py`, `test_schema_detector.py`, `test_edge_cases.py`, `test_string_subtraction_regression.py`
  - Cleaning, Plans & Versioning: `test_phase2_quality.py`, `test_phase2_rule_engine.py`, `test_phase2_versioning.py`, `test_cleaning_plan_sync.py`, `test_deterministic_cleaning_plan.py`, `test_plan_editing.py`, `test_audit_event_versions.py`
  - ML & Pipeline: `test_target_analyzer.py`, `test_feature_exclusion.py`, `test_leakage_detector.py`, `test_ml_splitting.py`, `test_ml_transformations.py`, `test_pipeline_exporter.py`, `test_pipeline_reproducibility.py`, `test_export_pipeline_contract.py`, `test_dataset_agnostic_engineering.py`, `test_generic_dataset_matrix.py`
  - EDA: `test_eda_categorical.py`, `test_eda_numerical.py`, `test_eda_correlations.py`, `test_eda_findings.py`, `test_eda_immutability.py`, `test_eda_statistics.py`, `test_eda_target.py`, `test_eda_visualization.py`, `test_eda_correctness.py`
  - Phase 5 Prep & Packaging: `test_prep_config.py`, `test_prep_immutability.py`, `test_prep_leakage_gate.py`, `test_prep_manifest.py`, `test_prep_ml_testing_linkage.py`, `test_prep_pipeline_reuse.py`, `test_prep_target_protection.py`, `test_prep_validation_gate.py`, `test_analytics_ready_policy_contract.py`, `test_analytics_ready_quality_contract.py`, `test_artifact_preview.py`
- **Root E2E Test**: `test_phase6_e2e.py` (full upload → plan → clean → lineage → EDA → leakage scan → prep → artifact download & path traversal guard).

Run backend tests:
```bash
pytest
```

### Frontend Test Suite (`vitest`)
Verified passing via `npm --prefix frontend run test` (**2 test files, 5 tests**):
- `frontend/src/__tests__/client.test.ts` (2 tests)
- `frontend/src/__tests__/CleaningReviewPage.test.tsx` (3 tests)

---

## 10. Known Implementation Nuances & Design Guardrails

Inspecting the codebase reveals several important implementation details to keep in mind when developing or integrating with DataForge:
1. **Upload Format Support**: `backend/config.py` configures `ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".json"}` (`MAX_UPLOAD_SIZE_MB = 100`), while `UploadPage.tsx` currently displays `<input accept=".csv,.parquet,.tsv,.json">` and mentions `.parquet`/`.tsv`. Submitting `.xlsx` works on the backend, while `.parquet`/`.tsv` uploads are rejected by `validate_file_metadata` unless added to `ALLOWED_EXTENSIONS` and `reader.py`.
2. **Dark/Light Theme Coupling**: `ThemeContext.tsx` defaults to `'dark'` and sets `data-theme`, while `theme.css`, `TopBar.tsx`, and `Sidebar.tsx` use a fixed dark shell (`#0d121d`) with a light main workspace surface (`#f4f6f9`) in `:root`.
3. **Version Selector Behavior in TopBar**: `DatasetContext.tsx` exposes `switchVersion`, `availableVersions`, and `selectedVersionId` (used by `Header.tsx`), while the active `AppShell` uses `TopBar.tsx` which displays the active filename without a version dropdown (defaulting to `latest` complete version).
4. **Manual Test Scripts**: `test_phase4_manual.py` and `test_phase5_manual.py` check `health_resp.json().get("phase") == 4` or `5`, whereas `backend/main.py` currently returns `"phase": 6`.
5. **Cleaning Plan Hash Stability**: Any modification to `canonical_actions` or `selected_action_ids` in the UI must be saved via `POST /api/datasets/{dataset_id}/plan/update` before `POST /api/datasets/{dataset_id}/clean` is invoked; `execute_cleaning` enforces hash and revision checks against the server-stored plan.
