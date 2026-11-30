AUTOMATED DATA PREPARATION ENGINE
Master Build Specification + Phase-Gated Agent Prompt
Deterministic • Reproducible • Explainable • Validation-First
PurposeThis document is the single source of truth for the coding agent. The agent must implement the product one phase at a time. A later phase MUST NOT be implemented until the current phase is working, tested, reviewed, and explicitly approved.
How to use this document
Give the entire document to the coding agent as the master specification.
Then send only the relevant phase prompt when you want implementation to begin.
The agent must treat the selected phase as the complete current scope—not as a suggestion to build the entire roadmap.
The agent must inspect the existing repository before changing anything and preserve working behavior.
At the end of every phase, the agent must run tests and demonstrate the acceptance criteria.
Do not move to the next phase until the current phase is explicitly approved by the project owner.
Non-negotiable ruleNo hallucinated implementation. No placeholder logic presented as complete. No fake outputs. No silently skipping failed requirements. If something is ambiguous, the agent must identify the ambiguity and choose the safest documented interpretation or ask for clarification.
1. Product Vision
Build a production-oriented data preparation and exploratory data analysis platform that converts raw datasets into validated, analysis-ready or machine-learning-ready datasets through deterministic programmatic inspection, statistical rules, transformation pipelines, validation, audit logs, and reproducible exports.
UPLOAD RAW DATA      ↓INGEST + VALIDATE      ↓PROFILE ENTIRE DATASET      ↓SCHEMA / COLUMN CLASSIFICATION      ↓QUALITY DETECTION      ↓RULE-BASED DECISION ENGINE      ↓TRANSFORMATION PIPELINE      ↓POST-TRANSFORMATION VALIDATION      ↓EDA / REPORTING      ↓REPRODUCIBLE EXPORTS
Core philosophy: the system must reason from the dataset itself. It must not inspect only a few rows and ask an LLM what to do. AI may optionally explain results, but deterministic code, statistics, and explicit rules control data transformations.
2. Product Principles
Data-first: inspect the complete dataset whenever technically feasible; use scalable profiling for large files.
Deterministic by default: the same input, configuration, and engine version should produce the same result.
No destructive guessing: suspicious data is flagged unless confidence and policy justify an automatic change.
Detection → Evidence → Decision → Action → Validation → Audit Log is the required pattern for transformations.
Never overwrite the immutable raw dataset.
Every transformation must be reproducible and inspectable.
Training workflows must prevent train/test leakage.
The UI must remain simple even though the backend is sophisticated.
Failures must be explicit; never claim success when a step failed or was skipped.
The system must distinguish safe automatic actions from review-required and high-risk actions.
3. Target User Workflows
Clean Dataset
Upload → profile → detect quality issues → apply safe cleaning → review risky actions → validate → export.
Exploratory Data Analysis
Upload → profile → generate dataset overview → distributions → relationships → anomalies → time-series analysis where relevant → report/export.
Prepare for Machine Learning
Upload → select target/problem → profile → split correctly → fit transformations on training data only → transform validation/test → leakage scan → validate → export datasets + pipeline.
Build Analysis Dataset
Upload one or more sources → schema/key checks → merge/join plan → duplication checks → business-rule validation → prepared analytical table.
4. Recommended Technical Architecture
Backend: Python.
API layer: FastAPI.
Tabular processing: pandas for compatibility; Polars and/or DuckDB for scalable processing.
Columnar/storage optimization: PyArrow + Parquet.
Scientific/statistical layer: NumPy, SciPy, scikit-learn where appropriate.
Visualization/reporting: Plotly or another controlled charting library; reports should be generated from validated results.
Frontend: React/Next.js or the existing project frontend; do not replace the current stack without a reason.
Background processing: a job queue/worker architecture when processing becomes asynchronous.
Metadata/state: PostgreSQL or the project's existing relational database.
Object/file storage: local development storage with an abstraction that can later target S3-compatible storage.
Testing: pytest for backend/unit/integration tests; frontend test framework appropriate to the existing stack.
Containerization: Docker for reproducible development/deployment.
Observability: structured logs, job status, processing duration, failures, and engine version.
Technology ruleUse the existing repository's stack if one already exists. Do not rewrite the application merely to match this recommendation. Introduce a technology only when it solves a concrete requirement.
5. Core Backend Structure
backend/├── api/│   ├── upload.py│   ├── datasets.py│   ├── profiling.py│   ├── cleaning.py│   ├── transformation.py│   ├── validation.py│   ├── eda.py│   └── export.py├── ingestion/│   ├── csv_reader.py│   ├── excel_reader.py│   ├── json_reader.py│   ├── file_validator.py│   └── encoding_detector.py├── profiling/│   ├── profiler.py│   ├── schema_detector.py│   ├── column_classifier.py│   ├── statistics.py│   └── sampling.py├── quality/│   ├── missing.py│   ├── duplicates.py│   ├── outliers.py│   ├── validity.py│   ├── consistency.py│   └── anomalies.py├── rules/│   ├── rule_engine.py│   ├── numerical_rules.py│   ├── categorical_rules.py│   ├── datetime_rules.py│   ├── identifier_rules.py│   └── ml_rules.py├── transformations/│   ├── missing.py│   ├── duplicates.py│   ├── types.py│   ├── categorical.py│   ├── encoding.py│   ├── scaling.py│   ├── datetime.py│   └── feature_engineering.py├── ml/│   ├── splitting.py│   ├── leakage.py│   └── preprocessing.py├── eda/│   ├── distributions.py│   ├── correlations.py│   ├── relationships.py│   ├── time_series.py│   └── visualization.py├── pipeline/│   ├── models.py│   ├── builder.py│   ├── executor.py│   ├── validator.py│   └── exporter.py├── reports/│   ├── quality_report.py│   └── eda_report.py└── tests/    ├── unit/    ├── integration/    ├── fixtures/    └── regression/
6. Data Ingestion & Collection
MVP formats: CSV, XLSX, JSON.
Later: SQL databases, APIs, Parquet, cloud storage, Google Sheets.
Preserve original filename as metadata but assign an internal safe dataset ID/name.
Never overwrite the raw upload.
Detect encoding and delimiter for CSV.
Handle malformed rows explicitly.
Detect duplicate column names.
Validate headers and empty files.
Record file size, format, encoding, delimiter, sheets, row/column counts, upload time, and engine version.
For multiple datasets, require explicit or strongly evidenced join keys; check cardinality before merging.
Before a join, estimate one-to-one, one-to-many, many-to-one, or many-to-many relationships and warn about row multiplication.
7. Schema & Column Intelligence
Classify columns using multiple signals rather than only native dtype.
Numerical
Categorical
Ordinal
Datetime
Boolean
Identifier
Text
Constant
High-cardinality
Unknown/ambiguous
Signals should include dtype, parse success rate, uniqueness ratio, cardinality, value patterns, missingness, distribution, and column-name hints.
Column-name hints are supporting evidence, never the only decision rule.
Assign confidence and expose ambiguous classifications to the user.
Never automatically drop an identifier merely because it is unique.
8. Dataset Profiling
Dataset-level: rows, columns, memory footprint, missing cells, duplicate rows, data types, unique counts, time range.
Numerical: count, missing, unique, min/max, mean, median, standard deviation, variance, quartiles, IQR, skewness, kurtosis, zero/negative counts.
Categorical: unique count, frequency distribution, missingness, rare categories, cardinality.
Datetime: parse rate, min/max, invalid/future dates, time gaps, frequency.
Text: length statistics, empty strings, basic pattern information.
For very large datasets, use scalable/approximate statistics where necessary and label them as such.
9. Cleaning & Quality Engine
Missing values
Detect cell-level, row-level, and column-level missingness.
Measure missing rate and missingness patterns.
Support drop, mean, median, mode, constant, forward fill, backward fill, interpolation, group-wise and future advanced methods.
Consider missingness-indicator features when appropriate.
Do not impute blindly; recommendations must be based on data type, distribution, missing rate, and workflow.
Duplicates
Exact duplicate rows.
Duplicate keys/IDs.
Potential near-duplicates as a review-only feature.
Never delete records solely because an ID repeats; determine whether repeated IDs are legitimate one-to-many records.
Outliers
IQR, z-score, modified z-score, percentile methods.
Later: Isolation Forest, LOF, DBSCAN for multivariate anomalies.
Outlier does not mean invalid. Default behavior should be flag/review, not deletion.
Record method, threshold, affected rows, and proposed action.
Validity & consistency
Negative ages, impossible ranges, invalid dates, inconsistent units, contradictory dates, empty strings, impossible percentages, etc., where domain semantics justify the rule.
Generic rules must not assume business meaning. Allow user-defined constraints.
Use warning/suspicious/invalid categories rather than pretending every anomaly has one correct interpretation.
10. Transformation Engine
Type conversion and safe parsing.
Whitespace/case normalization where appropriate.
Categorical encoding: one-hot, ordinal, label, frequency; target encoding only with strict leakage controls.
Scaling: StandardScaler, MinMaxScaler, RobustScaler.
Datetime extraction: year, month, day, weekday, quarter, etc., only when useful to the selected objective.
Feature engineering: ratios, differences, aggregations, date-derived features, with explicit lineage.
Do not transform IDs as ordinary features unless the user explicitly requests it and the workflow supports it.
Never perform transformations that require learned parameters on the full dataset before a train/test split.
11. ML Preparation
User selects target and problem type: regression, classification, or other supported task.
Support train/test and train/validation/test splits.
Support random, stratified, chronological/time-series, and grouped splitting where appropriate.
For time-dependent data, avoid random leakage by default.
Fit imputers, scalers, encoders, feature selectors, etc. on training data only; apply learned parameters to validation/test.
Store split seed, ratios, strategy, grouping column, and timestamp.
Export prepared train/validation/test files and the reproducible preprocessing pipeline.
12. Leakage Detection
Future timestamp features.
Post-outcome columns.
Duplicate target information.
Suspiciously perfect/high relationships.
Identifiers encoding outcomes.
Train/test contamination.
Pre-split preprocessing.
Phrase results conservatively: 'No obvious leakage pattern detected' rather than 'No leakage exists.'
13. EDA Engine
Dataset overview and schema.
Missingness visualization.
Numerical distributions and boxplots.
Categorical frequency charts.
Correlation analysis with appropriate caveats.
Numerical-vs-numerical relationships.
Categorical-vs-numerical comparisons.
Datetime/time-series trends, gaps, and seasonality indicators where appropriate.
Target-focused analysis when a target is defined.
Automatically select a limited set of relevant charts rather than flooding the user with plots.
Numerical + numerical → scatter/correlation.
Categorical + numerical → grouped summaries/boxplots.
Datetime + numerical → line chart.
Categorical → frequency bar chart.
Numerical distribution → histogram/boxplot.
14. Rule Engine & Decision Policy
RULE RESULT├── detection├── evidence/statistics├── recommendation├── confidence├── risk level├── proposed action├── parameters└── validation requirements
SAFE: deterministic, low-risk operations such as safe parsing or exact duplicate removal when semantics are clear.
REVIEW: outlier treatment, ambiguous category normalization, column removal, aggressive imputation, etc.
HIGH-RISK: fuzzy record merging, target-related transformations, target encoding, destructive row deletion, leakage-sensitive operations.
The engine must be configurable so policies can change without rewriting transformation code.
15. Pipeline System
Build a structured pipeline object before execution.
Each step must have an ID, type, target columns, parameters, reason, confidence, risk, and dependency order.
Validate the plan before execution.
Execute in deterministic order.
Capture before/after metrics.
Validate after every critical step and at the end.
Persist a pipeline manifest with engine version and configuration.
Generate executable Python where practical.
16. Validation Engine
Schema validation before and after processing.
Expected row/column counts and changes.
Missingness checks.
Duplicate checks.
Data type checks.
Range and domain checks.
Train/test schema consistency.
No accidental target removal.
No unexpected row multiplication after joins.
Verify output can be read back successfully.
If validation fails, mark the job failed or review-required; never silently export as 'ready'.
17. Auditability & Reproducibility
Immutable raw input.
Dataset versions.
Transformation log.
Rule decisions.
Parameters used.
Random seeds.
Engine/software version.
Input hash and output hash where practical.
Generated Python pipeline.
JSON pipeline manifest.
Quality report and EDA report.
TRANSFORMATION LOGColumn: AgeOperation: Median imputationBefore missing: 241After missing: 0Method: medianParameter: 31Reason: numerical + moderate missingness + skewRisk: SAFE/REVIEWValidation: passedEngine version: x.y.z
18. Large Dataset Strategy
Do not assume every dataset fits in RAM.
Use chunking, Polars, DuckDB, PyArrow and Parquet where appropriate.
Separate metadata/profiling from full materialization.
Use progress reporting for long-running jobs.
Apply resource limits and cancellation.
Keep processing modular so the engine can scale from local development to workers/object storage later.
19. Security & Privacy
Treat uploaded files as untrusted data.
Never execute code contained in uploaded files.
Validate file type and size.
Use isolated processing where possible.
Use safe filenames and dataset IDs.
Restrict resource usage to prevent denial-of-service through huge/malformed files.
Use temporary storage and explicit retention/deletion policy.
Do not send raw datasets to an LLM by default.
Avoid logging sensitive cell values; log statistics and metadata instead.
Design for authentication/authorization before multi-user deployment.
20. UI Requirements
Simple landing/upload experience.
Objective selection: Clean, EDA, ML Preparation, Analysis Dataset.
Processing screen with real progress/status.
Data quality dashboard.
Preparation plan with SAFE / REVIEW / HIGH-RISK grouping.
Before/after preview.
Column-level explanations.
Transformation timeline.
Validation result.
Output center with downloads.
Advanced/custom controls must exist without overwhelming the default flow.
21. Output Package
prepared_dataset.csv
prepared_dataset.xlsx where supported
prepared_train.csv / prepared_validation.csv / prepared_test.csv for ML workflows
pipeline.json
preprocessing_pipeline.py
data_quality_report
eda_report
transformation_log.json
schema.json
22. Five-Phase Implementation Roadmap
PHASE 1 — Ingestion, Profiling & Schema Intelligence
Scope: Build the trustworthy foundation: upload, file validation, dataset identity, raw preservation, complete/scalable profiling, schema detection, column classification, dataset summary, and tests.
Exit result: Working upload → profile → schema result. No cleaning/transformation/EDA automation yet.
PHASE 2 — Data Quality & Deterministic Cleaning
Scope: Implement missing-value analysis, exact duplicates, datatype correction, validity/consistency checks, outlier detection, rule engine, risk levels, preparation plan, and safe/review workflow.
Exit result: Working rule-based cleaning engine with evidence, decisions, actions, validation, and audit log.
PHASE 3 — Transformation, ML Preparation & Leakage Protection
Scope: Implement encoding, scaling, datetime features, controlled feature engineering, split strategies, train-only fitting, preprocessing pipeline generation, and leakage checks.
Exit result: A raw ML dataset can become reproducible train/validation/test outputs without leakage-prone preprocessing.
PHASE 4 — EDA, Reporting & Export
Scope: Implement automatic EDA, visualization selection, quality scoring, interactive/report outputs, before/after comparisons, and complete export package.
Exit result: A user can obtain a useful EDA report and complete prepared-data package from the UI.
PHASE 5 — Production Hardening, Scale & Extensibility
Scope: Add large-file execution, workers/jobs, persistence, dataset versioning, security hardening, observability, performance testing, custom rules, connector architecture, and deployment readiness.
Exit result: The system behaves like a real product rather than a demo and can safely process larger workloads.
23. Phase Gate Protocol
Read the master specification and ONLY the requested phase prompt.
Inspect repository structure and current implementation.
Identify what already exists; do not rebuild working components unnecessarily.
Create a short implementation plan for the selected phase.
Implement only the phase scope.
Write or update tests before declaring completion.
Run tests and real dataset fixtures.
Check failure paths, edge cases, and regression behavior.
Demonstrate each phase acceptance criterion.
Produce a concise completion report: changed files, tests run, results, known limitations, and exact next step.
STOP. Do not implement the next phase until explicitly instructed.
24. Phase 1 Prompt — Copy/Paste
Agent instructionPaste the following as a separate message after giving the agent this master document.
PHASE 1 ONLY — IMPLEMENT INGESTION, PROFILING & SCHEMA INTELLIGENCEYou are implementing ONLY Phase 1 from the master specification.Do NOT implement Phase 2, 3, 4, or 5.Do NOT add automatic cleaning, transformation, ML preparation, leakage detection,EDA automation, or unrelated features except minimal internal scaffolding requiredfor Phase 1.First inspect the existing repository and preserve working architecture.Phase 1 must deliver:1. CSV/XLSX/JSON ingestion.2. Safe dataset ID/name generation while preserving the raw source.3. File validation and useful error messages.4. Complete dataset profiling using scalable logic where needed.5. Schema detection and column classification.6. Confidence/ambiguity handling.7. Dataset summary returned through the API/UI.8. Tests for normal, malformed, empty, mixed-type, missing-value, duplicate-column,   datetime-like, identifier-like, categorical, numerical, boolean, and ambiguous data.Do NOT use an LLM to decide schema or inspect only the first five rows.Use programmatic/statistical logic over the dataset, with scalable alternativesfor large files.Every result must be reproducible.Every ambiguous classification must be surfaced rather than guessed.Acceptance criteria:- Uploading valid CSV/XLSX/JSON succeeds.- Invalid/empty/malformed files fail gracefully.- Raw input remains untouched.- Row/column counts are correct.- Column statistics are correct.- Column classifications are explainable and confidence-aware.- Duplicate column names are handled explicitly.- Large-file strategy does not blindly load unlimited data into memory.- Tests pass.- No Phase 2+ feature is presented as complete.When complete, STOP and report:• files changed• architecture decisions• tests executed• test results• known limitations• exact Phase 1 acceptance statusDo not continue to Phase 2.
25. Phase 2 Prompt — Copy/Paste
PHASE 2 ONLY — IMPLEMENT DATA QUALITY & DETERMINISTIC CLEANINGImplement ONLY Phase 2. Do not implement Phase 3, 4, or 5.Prerequisite:Phase 1 must already be approved and passing.Build:• missing-value detection and strategy recommendations• exact duplicate detection• duplicate-key analysis• safe datatype correction• categorical consistency checks• numerical validity/range checks where justified• outlier detection using IQR/z-score/modified z-score• rule engine with evidence, confidence and risk• SAFE / REVIEW / HIGH-RISK action classification• preparation plan• execution of approved actions• before/after metrics• post-step validation• transformation/audit logCritical rule:Outlier does not mean bad data. Default to flag/review unless a documented rulemakes automatic action safe.Do not silently delete data.Do not use an LLM as the transformation decision-maker.Do not add ML scaling/encoding or train/test splitting.Acceptance:• Rules operate from actual computed dataset statistics.• Every action has detection → evidence → decision → action → validation → log.• Safe actions work automatically.• Review actions require user approval.• High-risk actions are not silently applied.• Failed validation prevents a false 'ready' result.• Tests cover edge cases and regressions.STOP after Phase 2 and report completion. Do not implement Phase 3.
26. Phase 3 Prompt — Copy/Paste
PHASE 3 ONLY — IMPLEMENT TRANSFORMATION, ML PREPARATION & LEAKAGE PROTECTIONImplement ONLY Phase 3.Prerequisite: Phase 1 and Phase 2 are approved and passing.Build:• categorical encoding• numerical scaling• datetime feature extraction• controlled feature engineering• target/problem configuration• train/test and train/validation/test splitting• stratified splitting• chronological splitting for time-dependent data• grouped splitting where appropriate• train-only fitting of learned preprocessing• reusable preprocessing pipeline• leakage checks• pipeline JSON manifest• reproducible Python pipeline exportNon-negotiable:Never fit imputers, encoders, scalers, feature selectors or other learnedtransformations on the full dataset before splitting.For time-series workflows, do not default to random splitting.Do not claim leakage is impossible to detect. Report 'obvious/suspected patterns'with evidence.Acceptance:• Prepared train/test outputs have consistent schemas.• Transformations are fit only on training data.• Random seeds/configuration are persisted.• Leakage-sensitive tests exist.• Pipeline reproduction produces equivalent output.• No Phase 4/5 scope is implemented.STOP after Phase 3.
27. Phase 4 Prompt — Copy/Paste
PHASE 4 ONLY — IMPLEMENT EDA, REPORTING & EXPORTImplement ONLY Phase 4.Prerequisite: Phases 1–3 are approved and passing.Build:• automated dataset overview• missingness analysis• numerical distributions• categorical distributions• outlier visualization• correlation analysis• bivariate relationship analysis• time-series analysis when relevant• target-focused analysis when configured• automatic chart selection• limited high-value visualizations• data quality score with documented formula• before/after comparisons• EDA report• data quality report• final output center• CSV/XLSX/JSON/report/pipeline exportsDo not generate meaningless chart spam.Charts must be selected based on column types and objective.Acceptance:• EDA is reproducible.• Charts correspond to validated data.• Reports explain methodology.• Downloads contain real generated artifacts.• Exported data can be reloaded successfully.• No fake placeholders remain.STOP after Phase 4.
28. Phase 5 Prompt — Copy/Paste
PHASE 5 ONLY — PRODUCTION HARDENING, SCALE & EXTENSIBILITYImplement ONLY Phase 5.Prerequisite: Phases 1–4 are approved and passing.Build:• large-file processing strategy• asynchronous jobs/workers where required• progress and cancellation• persistent dataset/job metadata• dataset versioning• secure temporary storage and deletion• resource limits• structured logging• monitoring/observability hooks• performance/load tests• connector abstractions for future SQL/API sources• custom user-defined validation rules• deployment configuration• security hardening• regression suiteDo not compromise deterministic processing for convenience.Do not expose sensitive dataset values in logs.Do not execute uploaded code.Acceptance:• Large datasets can be processed within defined resource limits.• Jobs have clear states: queued/running/succeeded/failed/cancelled.• Version history is recoverable.• Security tests and resource-limit tests pass.• Existing Phase 1–4 functionality remains intact.• Production deployment is documented.STOP after Phase 5.
29. Testing Strategy
Unit tests for every detector, classifier, rule, transformation and validator.
Integration tests for full upload-to-output workflows.
Regression fixtures for known datasets.
Property-based tests where useful for data transformations.
Golden/snapshot tests for pipeline manifests and report structure where appropriate.
Edge cases: empty dataset, one row, one column, all-null column, all-unique column, constant column, mixed types, extreme values, malformed dates, duplicate headers, Unicode, unusual delimiters, very wide data.
ML tests specifically verify no preprocessing leakage.
Performance tests for progressively larger files.
30. Engineering Guardrails for the Agent
Never say a feature is implemented until it actually exists and passes tests.
Never create fake sample output to imply real processing works.
Never hide exceptions behind broad silent catches.
Never overwrite working code without inspecting dependencies.
Never add dependencies without explaining why they are needed.
Never change APIs/contracts without checking existing consumers.
Never implement future phases because they seem easy or related.
Prefer small, testable modules over one giant processing script.
Use typed models/configuration for pipeline steps.
Keep business rules separate from execution code.
Make thresholds configurable and document defaults.
Record engine version and rule-set version in outputs.
31. Definition of Done
A phase is NOT done when the code is written.A phase is done only when the specified behavior works on real fixtures, tests pass, failure paths are handled, outputs are validated, and the phase acceptance criteria have been demonstrated and explicitly approved.
Requirement implemented.
Tests written.
Tests passing.
Edge cases checked.
Real data fixture checked.
No silent failures.
No unrelated scope creep.
Documentation updated.
Reproducibility verified where applicable.
Completion report produced.
STOP until next phase is authorized.
32. Final Product Definition
The finished product should feel simple to the user while containing a rigorous backend engine.
USERUpload datasetSelect objective        ↓SYSTEMInspect dataUnderstand schemaMeasure qualityBuild evidence-backed preparation planApply safe changesRequest review for uncertain/high-risk changesTransform correctlyPrevent leakageValidate outputGenerate EDA/reportCreate reproducible pipeline        ↓OUTPUTValidated, ready-to-use dataset+ train/test datasets where applicable+ quality report+ EDA report+ transformation log+ pipeline.json+ preprocessing_pipeline.py
North-star principleThe product should automate the repetitive work a good analyst/data scientist normally performs manually—but it must preserve the analyst's ability to understand, review, reproduce, and override decisions.