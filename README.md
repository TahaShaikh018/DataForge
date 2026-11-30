<div align="center">

# DataForge

### *Clean Data. Smarter Decisions.*

**A deterministic, reproducible, explainable, and validation-first automated data preparation, exploratory data analysis (EDA), and ML pipeline engineering platform.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.2-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.3-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Vite](https://img.shields.io/badge/Vite-5.1-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vitejs.dev/)

[Problem Statement](#-problem-statement) · [The Solution](#-the-dataforge-solution) · [Screenshots](#-workstation-walkthrough) · [Features](#-core-features-phases-16) · [Architecture](#-architecture--data-flow) · [Quick Start](#-quick-start) · [Full Docs](./DOCUMENTATION.md)

</div>

---

## 🎯 Problem Statement

Preparing raw tabular data for analytics or machine learning in real-world workflows is notoriously fragile, error-prone, and difficult to reproduce:

1. **Ad-hoc, non-reproducible scripts:** Data cleaning often happens in throwaway notebooks where transformations are applied in inconsistent order, raw datasets are mutated in place, and production inference pipelines diverge from training preprocessing.
2. **Silent train/test data leakage:** Fitting imputers, scalers, or encoders on the full dataset *before* splitting—or leaking post-outcome, duplicate, or target-proxy features—inflates offline metrics and fails in production.
3. **Blind automation & destructive guessing:** Naive auto-cleaners drop identifiers, fabricate missing primary keys, overwrite valid outliers, or ask an LLM to guess transformations from a 5-row sample without statistical evidence.
4. **Numeric-shaped strings & schema drift:** CSV datasets frequently hide numbers as object strings (e.g., `"NaN"`, `"?"`, `"n/a"`), break downstream tools with trailing whitespace or casing variants, or silently drop columns between train, validation, and test splits.
5. **Unverified exports:** Datasets are often exported without post-write checks, checksums, or proof that the exported preprocessing code actually reproduces the prepared training matrix.

---

## 💡 The DataForge Solution

**DataForge** replaces ad-hoc scripts and black-box guesswork with a **6-phase deterministic data preparation & intelligence engine** backed by an interactive **Enterprise Analyst Workstation UI**:

- **Inspects the dataset programmatically first:** Every decision follows **`Detection → Evidence → Decision → Action → Validation → Audit Log`** with explicit confidence scores, statistical metrics, and human-readable reasoning.
- **Protects raw data & separates dataset lineage from ML splits:** Uploaded files are preserved untouched as immutable `v1`. Approved cleaning produces Parquet snapshots (`v2`, `v3`, ...) of *complete datasets*, while ML splits and packaged outputs live in an isolated `data/preparations/` namespace with SHA-256 provenance.
- **Risk-tiered human-in-the-loop governance:** Cleaning actions are classified as **`SAFE`**, **`REVIEW`**, or **`HIGH_RISK`**. Optimistic plan revisions (`plan_revision` / `409 Conflict`) and canonical SHA-256 plan hashes prevent stale or tampered execution.
- **Zero-leakage ML preparation:** Targets `(X, y)` are separated early; transformers fit **strictly on `X_train`**; `ML_TESTING` verifies row-level SHA-256 split provenance to block full-dataset reuse or train/test overlap; and an **automated equivalence test** runs the exported standalone `preprocessing_pipeline.py` script via `exec()` and asserts numerical equivalence (`rtol=1e-3`, `atol=1e-3`) against `prepared_train`.
- **Atomic, checksum-verified packaging:** Every preparation package writes through `.staging/`, reloads artifacts from disk to verify integrity, and emits `dataset_manifest.json`, `validation_report.json`, and `checksums.json` (SHA-256).

---

## 📸 Workstation Walkthrough

### 1. Workstation Control Center (`/dashboard`)
Real-time command center displaying session dataset status, computed Data Health Score, active Target Leakage Protection status, and quick-launch cards into every analysis and preparation module.

![Workstation Control Center](./Screenshots/Screenshot%202026-11-30%20191545.png)

---

### 2. Dataset Overview & Schema Intelligence (`/overview`)
Multi-signal schema inference classifies every column (`numerical`, `categorical`, `boolean`, `datetime`, `ordinal`, `identifier`, `text`, `constant`, `high-cardinality`), surfaces target/ID/datetime markers, and provides a searchable 15-row preview grid.

![Dataset Overview & Schema Intelligence](./Screenshots/Screenshot%202026-11-30%20191609.png)

---

### 3. Data Quality Control Center (`/quality`)
Deterministic quality evidence audit highlighting exact duplicate rows, overall and per-column missingness rates, unique value counts, risk severity badges, and recommended remediation actions.

![Data Quality Control Center](./Screenshots/Screenshot%202026-11-30%20191624.png)

---

### 4. Deterministic Cleaning Plan & Action Review (`/cleaning`)
Interactive 4-step workflow (`Analyze → Plan → Review → Execute`) with risk-tiered action cards (`SAFE` deduplication vs. `REVIEW` IQR/MAD outlier flags), inline plan editing/custom rules, quality score gauge, and confirmation gates for non-SAFE actions.

![Deterministic Cleaning Plan & Action Review](./Screenshots/Screenshot%202026-11-30%20191648.png)

---

### 5. ML Preparation Studio & Leakage Gate (`/ml-preparation`)
Real-time target leakage scanning (`PASS` / `WARNING` / `BLOCKED`), target & split strategy selection (`random`, `stratified`, `chronological`, `grouped`), manual feature exclusion matrix, and strictly train-only pipeline fitting.

![ML Preparation Studio & Leakage Gate](./Screenshots/Screenshot%202026-11-30%20191742.png)

---

### 6. Final Dataset Preparation & Packaging Gate (`/prep-gate`)
3-step readiness wizard (`Plan & Config → Review & Approve → Validate & Export`) supporting **`ML_TRAINING`**, **`ANALYTICS_READY`**, **`ML_TESTING`**, and **`ML_INFERENCE`** modes with CSV/Parquet export and SHA-256 verification.

![Final Dataset Preparation & Packaging Gate](./Screenshots/Screenshot%202026-11-30%20191802.png)

---

## ✨ Core Features (Phases 1–6)

### Phase 1 — Ingestion, Profiling, Schema Intelligence & Quality Detection
- **Multi-format ingestion:** Supports `.csv` (auto-detects `utf-8` / `utf-8-sig` / `latin1` / `cp1252` encoding and `,` / `;` / `\t` / `|` delimiters, with malformed-row fallback), `.xlsx` (sheet discovery via `openpyxl`), and `.json` (array of objects or columnar dictionary).
- **Duplicate header protection:** Detects and disambiguates duplicate column headers (`{col}_{i}`) while preserving `original_headers` in metadata.
- **Multi-signal schema classifier:** Evaluates native dtypes, missing-token normalization (`""`, `"na"`, `"n/a"`, `"null"`, `"none"`, `"?"`, `"nan"`, `"missing"`), uniqueness ratios, numeric coercibility (`>= 90%`), datetime parse rates (`>= 80%`), ordinal value sets, and name hints—flagging ambiguous columns instead of guessing.
- **Quality scanners:** Exact row duplicates + identifier duplicate key conflict checks; IQR, Z-score (`|z| > 3.0`), and Modified Z-score via MAD (`> 3.5`) outlier detection with `N < 15` small-sample warnings; whitespace and positive-domain validity checks.

### Phase 2 — Rule-Based Cleaning, Plan Governance & Lineage Versioning
- **Deterministic Rule Engine & Risk Matrix:** Proposes evidence-backed actions (`remove_exact_duplicates`, `trim_whitespace`, `median/mean/mode_imputation`, `drop_column`, and non-destructive `flag_duplicate_keys`, `flag_missing_identifier`, `flag_outliers`).
- **Plan Sync & Security:** Optimistic concurrency via `plan_revision` (`409 STALE_CLEANING_PLAN`), canonical SHA-256 plan hashing resilient to JS/JSON float roundtrips, and idempotent re-execution of `EXECUTED` plans.
- **Post-Transformation Validation & Parquet Versioning:** Verifies row-count deltas, no unexpected dropped columns, zero remaining nulls in imputed columns, and zero new nulls in untouched columns before committing Parquet snapshots (`v2`, `v3`, ...) and audit log entries.

### Phase 3 — ML Preparation, Leakage Detection & Pipeline Export
- **Target Analysis & Early Separation:** Detects `binary_classification`, `multiclass_classification`, `regression`, and `datetime_target`; separates `X` and `y` before any transformation.
- **Automatic Feature Exclusion:** Filters user exclusions, all-null columns, constant/near-constant (`>= 99%`) columns, identifiers, and high-cardinality categoricals while retaining numeric-coercible string columns.
- **Leakage Scanner:** Flags exact target matches (`CONFIRMED_LEAKAGE`), correlation proxies (`|r| >= 0.999` confirmed, `>= 0.95` potential), post-outcome column name hints (`discharge_date`, `settlement`, `refund`, `payout`, etc.), redundant duplicate features, and cross-split contamination.
- **Target-Aware Splitting & Row Provenance:** Supports `random`, `stratified`, `chronological`, and `grouped` (zero entity overlap) splits, generating stable SHA-256 row IDs (`pk_*` / `rid_*`), `split_hash`, and `partition_membership_hash`.
- **Train-Only Ordered Pipeline & Code Export:** Enforces `selection → datetime → imputation → feature_engineering → encoding → scaling`, fits strictly on `X_train`, tracks feature lineage, and exports `pipeline.json` + standalone executable `preprocessing_pipeline.py`.

### Phase 4 — Exploratory Data Analysis (EDA) Engine
- **Zero-mutation execution:** Runs on an isolated shallow copy (`df.copy()`), auto-triggered in the background after cleaning or manually from `/eda`.
- **Statistical & Visual Intelligence:**
  - Benjamini-Hochberg FDR-corrected **Pearson & Spearman** correlation matrices and feature-target associations (ANOVA / Point-Biserial / Chi-Square & Cramér's V).
  - Precedence-based **distribution shape classification** (`INSUFFICIENT_DATA`, `NEAR_CONSTANT`, `ZERO_INFLATED`, `HEAVY_TAILED`, `POSITIVELY_SKEWED`, `NEGATIVELY_SKEWED`, `SYMMETRIC`).
  - **Categorical casing inconsistency** detection (e.g., `"Male"` vs `"male"`), **Jaccard co-missingness** pairs, **group-by** summaries (`N < 5` warnings), and **time-series** gap regularity & period-over-period trends.
  - Pre-binned JSON payloads (subsampled `<= 5000` rows) for histograms, boxplots, bar charts, scatter plots, and correlation heatmaps.

### Phase 5 — Final Preparation Modes, Quality Contracts & Packaging Gate
- **Four Preparation Modes:**
  - `ANALYTICS_READY`: Enforces the Analytics-Ready Quality Contract—auto-coerces `>= 95%` numeric-shaped strings, adds `{col}_was_missing` indicators for `>= 15%` missingness, imputes cleanly (forbidding identifier/target fabrication), applies direction-aware skew remediation (`yeo_johnson`, `log1p`, `sqrt`, `reflect_log1p`) verified to strictly reduce `|skew|`, and re-verifies CSV completeness from disk.
  - `ML_TRAINING`: Full split + train-only fit + automated `preprocessing_pipeline.py` equivalence verification (`rtol=1e-3`, `atol=1e-3`).
  - `ML_TESTING`: Resolves the prior `ML_TRAINING` pipeline, verifies disjoint split provenance against `train_row_ids`/`validation_row_ids`/`test_row_ids` (blocking full-dataset reuse or overlap), and transforms strictly without refitting.
  - `ML_INFERENCE`: Validates raw schema compatibility against training expectations and transforms unlabeled batches without refitting.
- **Atomic SHA-256 Packaging:** Stages exports in `.staging/`, validates reloaded shapes and checksums, and writes `dataset_manifest.json`, `validation_report.json`, and `checksums.json`.

### Phase 6 — Enterprise Analyst Workstation UI
- **12 Dedicated Views:** Dashboard, Ingest, Overview & Schema, Data Quality, Cleaning Review, EDA Insights, ML Preparation, Prep Gate, Export Center, Lineage & Audit, Prep History, and 404 fallback.
- **Productivity & Inspection Tools:** `Ctrl+K` global command search, `WorkflowStepper`, interactive `ChartRenderer` (Chart.js + custom SVG boxplots & HTML correlation heatmaps), `EditCleaningPlanModal`, `ConfirmationModal`, and `ArtifactViewerModal` (in-app paginated CSV/Parquet table viewer, collapsible JSON tree, line-numbered Python viewer, clipboard copy, and safe download).

---

## 🏗 Architecture & Data Flow

```mermaid
flowchart TD
    Upload["POST /api/upload (CSV / XLSX / JSON)"] --> RawStore["Immutable Raw Store (v1)"]
    RawStore --> Profile["Profiler + Schema Intelligence + Quality Checks"]
    Plan["POST /plan (Rule Engine + Risk Matrix)"] --> Edit["POST /plan/update (Revision + Hash Sync)"]
    Profile --> Plan
    Edit --> Clean["POST /clean (Atomic Execution + Post-Validator)"]
    Clean --> Version["Parquet Snapshot v2 (Complete Dataset Only)"]
    Clean -.->|"BackgroundTasks"| EDA["Phase 4 EDA Engine (eda_report.json + visualizations.json)"]
    Version --> EDA
    Version --> ML["Phase 3 ML Prep & Phase 5 Prep Gate"]
    ML --> PrepPkg["data/preparations/{dataset_id}/{prep_id}/"]
    PrepPkg --> Artifacts["Splits + pipeline.json + preprocessing_pipeline.py + dataset_manifest.json + checksums.json"]
```

---

## 🛠 Tech Stack

| Layer | Technologies |
|---|---|
| **Backend API** | Python 3.10+, FastAPI, Uvicorn, Pydantic v2, `python-multipart` |
| **Data & Statistics** | Pandas 2.0+, NumPy, SciPy (`stats`, `yeojohnson`, `boxcox`), PyArrow (Parquet), OpenPyXL |
| **Frontend UI** | React 18, TypeScript 5.3, Vite 5.1, React Router v7, Chart.js + `react-chartjs-2`, Lucide Icons |
| **Testing** | Pytest, HTTPX (`TestClient`), Vitest, React Testing Library, JSDOM |

---

## 📂 Project Structure

```text
DataForge/
├── backend/
│   ├── main.py                # FastAPI entrypoint, routers, /health, production SPA serving
│   ├── config.py              # Engine version, storage paths, upload limits
│   ├── api/                   # upload.py, cleaning.py, transformation.py, eda.py, prep.py
│   ├── ingestion/             # file_validator.py, reader.py
│   ├── profiling/             # schema_detector.py, profiler.py
│   ├── quality/               # missing.py, duplicates.py, outliers.py, validity.py
│   ├── rules/                 # models.py, risk_matrix.py, rule_engine.py
│   ├── transformations/       # executor.py, audit_log.py, datetime.py, imputation.py, encoding.py, scaling.py, feature_engineering.py
│   ├── validation/            # post_validator.py
│   ├── versioning/            # models.py, manager.py
│   ├── ml/                    # config.py, target_analyzer.py, exclusion.py, leakage.py, splitting.py, imbalance.py, provenance.py, artifact_manager.py
│   ├── pipeline/              # models.py, order.py, builder.py, executor.py, lineage.py, exporter.py
│   ├── eda/                   # report.py, config.py, storage.py, overview.py, target_analysis.py, distributions.py, numerical.py, categorical.py, missingness.py, outliers.py, correlations.py, relationships.py, group_analysis.py, time_series.py, statistics.py, findings.py, visualization.py
│   └── prep/                  # config.py, models.py, storage.py, modes.py, analytics_engine.py, target_protection.py, feature_selection.py, leakage_gate.py, pipeline_integration.py, quality.py, warnings.py, validation_gate.py, manifest.py, packager.py
├── frontend/
│   └── src/
│       ├── api/               # client.ts
│       ├── context/           # DatasetContext.tsx, ThemeContext.tsx
│       ├── routing/           # routes.ts
│       ├── pages/             # 12 workstation pages
│       └── components/        # layout/, common/, cleaning/, charts/, artifacts/
├── Screenshots/               # Workstation UI showcase screenshots
├── tests/
│   ├── unit/                  # 35 unit test modules
│   └── integration/           # 7 API integration test modules
├── DOCUMENTATION.md           # Exhaustive technical reference
├── package.json               # Root dev/build/test scripts
└── requirements.txt           # Python dependencies
```

---

## 🔌 REST API Summary

| Domain | Key Endpoints |
|---|---|
| **System** | `GET /health` |
| **Ingestion & Profile** | `POST /api/upload`, `GET /api/datasets`, `GET /api/datasets/{id}`, `GET /api/datasets/{id}/preview` |
| **Cleaning & Lineage** | `POST /api/datasets/{id}/plan`, `POST /api/datasets/{id}/plan/update`, `POST /api/datasets/{id}/clean`, `GET /api/datasets/{id}/audit-log`, `GET /api/datasets/{id}/lineage` |
| **ML Preparation** | `POST /api/datasets/{id}/ml/leakage-check`, `POST /api/datasets/{id}/ml/prep`, `GET /api/datasets/{id}/ml/pipeline` |
| **EDA Engine** | `POST /api/datasets/{id}/eda/analyze`, `GET /api/datasets/{id}/eda/report`, `GET /api/datasets/{id}/eda/findings`, `GET /api/datasets/{id}/eda/correlations`, `GET /api/datasets/{id}/eda/visualizations`, `GET /api/datasets/{id}/eda/summary` |
| **Prep Gate & Artifacts** | `POST /api/datasets/{id}/prepare/plan`, `POST /api/datasets/{id}/prepare/execute`, `GET /api/datasets/{id}/preparations`, `GET /api/datasets/{id}/preparations/{prep_id}/{manifest\|validation\|artifacts\|preview/{file}\|download/{file}}` |

> See **[DOCUMENTATION.md](./DOCUMENTATION.md)** for full request/response schemas, status codes, and module internals.

---

## 🚀 Quick Start

### Prerequisites
- **Python** `3.10+`
- **Node.js** `18+`

### 1. Install Dependencies
```bash
# Backend Python dependencies
pip install -r requirements.txt

# Root runner & Frontend React dependencies
npm install
npm --prefix frontend install
```

### 2. Run in Development Mode
Starts FastAPI on `http://127.0.0.1:8000` and Vite on `http://localhost:5173` (with `/api` proxied to `:8000`):
```bash
npm run dev
```
- **Workstation UI:** `http://localhost:5173`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### 3. Run in Production Mode (Single Server)
```bash
npm run build
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

---

## 🧪 Testing

```bash
# Backend unit, integration & E2E tests (207 tests collected)
pytest

# Frontend unit & component tests (Vitest — 2 test files, 5 tests passing)
npm --prefix frontend run test
```

---

## 👤 Author

**Taha Shaikh** — GitHub Portfolio: [@TahaShaikh018](https://github.com/TahaShaikh018)
