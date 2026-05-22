# Process Mining Pipeline — LLM Annotation Builder
## Grand Design & Implementation Reference

> **Document purpose:** Structured pipeline reference for LLM-assisted code generation and agent coding.  
> **Domain:** Industrial Maintenance (Diesel Generator & Transformer) — PLN Nusantara Power  
> **Method:** LLM Annotation Builder (Celonis-inspired) + PM4Py Process Discovery  

---

## Table of Contents

1. [Research Context](#1-research-context)
2. [Pipeline Architecture](#2-pipeline-architecture)
3. [Data Specification](#3-data-specification)
4. [Step 1 — Ingestion & Preprocessing](#4-step-1--ingestion--preprocessing)
5. [Step 2 — LLM Annotation Builder](#5-step-2--llm-annotation-builder)
6. [Step 3 — Process Model Discovery](#6-step-3--process-model-discovery)
7. [Step 4 — Conformance Checking](#7-step-4--conformance-checking)
8. [Step 5 — DFG Analysis & Reporting](#8-step-5--dfg-analysis--reporting)
9. [Experimental Scenarios](#9-experimental-scenarios)
10. [Conformance Results Reference](#10-conformance-results-reference)
11. [Domain Knowledge Tables](#11-domain-knowledge-tables)
12. [Prompt Engineering Specification](#12-prompt-engineering-specification)
13. [File Structure](#13-file-structure)
14. [Technology Stack](#14-technology-stack)
15. [Key Design Decisions](#15-key-design-decisions)
16. [Coding Agent Instructions](#16-coding-agent-instructions)

---

## 1. Research Context

### Problem Statement
Raw maintenance Work Task (WT) event logs from industrial power plants contain:
- **66+ unique activity names** — inconsistent naming, compound activities, abbreviations
- **~41% missing timestamps** — field data entry gaps
- **Compound activities** — e.g. `"PEMBERSIHAN, PEMERIKSAAN, PENGUKURAN DAN PENGGANTIAN CYLINDER HEAD"` (4 actions in 1 row)
- **Noise rows** — conditional instructions masquerading as events

This causes Process Mining to produce spaghetti models (As-Is: Fitness=0.999, Precision=0.314, F1=0.478) that cannot reveal meaningful process patterns.

### Research Contribution
**LLM Annotation Builder** — a pipeline that uses a Large Language Model to:
1. Annotate raw activity names into 6 standard categories
2. Enrich events with component metadata and sub-system classification
3. Detect process anomalies using explicit rules
4. Enable structured Petri Net discovery with meaningful patterns (Enriched: Precision=0.568, F1=0.705, +47% improvement)

### Reference
Extends Celonis AI Annotation Builder concept, adding:
- Missing timestamp handling (absent in Celonis product)
- Activity type filtering
- Industrial maintenance domain knowledge

---

## 2. Pipeline Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    PROCESS MINING PIPELINE                              │
│                                                                         │
│  INPUT                                                                  │
│  ┌──────────────────┐                                                   │
│  │ event_log-time   │  CSV, separator=;, encoding=utf-8-sig             │
│  │ .csv             │  Columns: Task ID, Task/Activity,                 │
│  │                  │           Actual Start, Actual Finish, Hours      │
│  └────────┬─────────┘                                                   │
│           │                                                             │
│           ▼                                                             │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │ STEP 1 — Ingestion & Preprocessing          [RULE-BASED]     │       │
│  │                                                              │       │
│  │  • Parse CSV (semicolon delimiter)                           │       │
│  │  • Group events by Task ID → case_id                         │       │
│  │  • Filter NOISE rows (conditional instructions)              │       │
│  │  • SPLIT compound activities → atomic events                 │       │
│  │    "PEMBERSIHAN, PEMERIKSAAN DAN PENGUKURAN X"               │       │
│  │    → [PEMBERSIHAN X] [PEMERIKSAAN X] [PENGUKURAN X]          │       │
│  │  • IMPUTE missing timestamps (proportional positioning)      │       │
│  │  • Constrain to work hours 08:00–16:30                       │       │
│  │  • Classify → abstracted_activity (6 categories)             │       │
│  │                                                              │       │
│  │  OUTPUT: log_raw.csv, log_enriched.csv                       │       │
│  └──────────────────────────┬───────────────────────────────────┘       │
│                             │                                           │
│                             ▼                                           │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │ STEP 2 — LLM Annotation Builder    [GENERATIVE AI]           │       │
│  │                                                              │       │
│  │  Provider: OpenRouter → deepseek/deepseek-v4-flash           │       │
│  │  Fallback: Rule-based if no API key                          │       │
│  │                                                              │       │
│  │  Prompt Strategy:                                            │       │
│  │  • SYSTEM: Role + Domain Knowledge Table + Output Contract   │       │
│  │  • FEW-SHOT: 2 examples (normal case + anomaly case)         │       │
│  │  • CHAIN-OF-THOUGHT: 6-step reasoning instruction            │       │
│  │  • CONSTRAINED OUTPUT: JSON schema, enum-limited fields      │       │
│  │  • temperature=0.0 (deterministic)                           │       │
│  │                                                              │       │
│  │  Per event output:                                           │       │
│  │  • component_name  — extracted component name (max 5 words)  │       │
│  │  • sub_system      — 10 categories (ENGINE_TOP_END, etc.)    │       │
│  │  • action_type     — validated/corrected category            │       │
│  │  • confidence      — 0.0–1.0 score                           │       │
│  │  • anomaly_flag    — true/false (rules R1–R6)                │       │
│  │  • anomaly_reason  — explanation if flagged                  │       │
│  │                                                              │       │
│  │  OUTPUT: log_enriched_ai.csv, annotation_log.json            │       │
│  └──────────────────────────┬───────────────────────────────────┘       │
│                             │                                           │
│                             ▼                                           │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │ STEP 3 — Process Model Discovery   [PM4PY]                   │       │
│  │                                                              │       │
│  │  Scenario A (As-Is):                                         │       │
│  │  • Input: log_raw.csv, activity_col='activity'               │       │
│  │  • Algorithm: Inductive Miner frequency (IMf)                │       │
│  │  • noise_threshold=0.20                                      │       │
│  │  • ProcessTree → Petri Net conversion                        │       │
│  │                                                              │       │
│  │  Scenario C (Enriched):                                      │       │
│  │  • Input: log_enriched.csv, activity_col='abstracted_activity'│      │
│  │  • Algorithm: Inductive Miner directly-follows (IMd)         │       │
│  │  • Rationale: better for 6-category logs with explicit loops │       │
│  │                                                              │       │
│  │  OUTPUT: model_asis.pnml, model_enriched.pnml                │       │
│  │          petri_net_asis.png, petri_net_enriched.png          │       │
│  └──────────────────────────┬───────────────────────────────────┘       │
│                             │                                           │
│                             ▼                                           │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │ STEP 4 — Conformance Checking      [TOKEN-BASED REPLAY]      │       │
│  │                                                              │       │
│  │  Method: Token-Based Replay (pm4py)                          │       │
│  │  Self-consistent: each scenario uses its OWN log + model     │       │
│  │                                                              │       │
│  │  Metrics computed:                                           │       │
│  │  • Fitness       — trace replay completeness                 │       │
│  │  • Precision     — model behavior tightness                  │       │
│  │  • Generalization— prediction of unseen traces               │       │
│  │  • Simplicity    — Occam's Razor (model compactness)         │       │
│  │  • F1(fit×prec)  — harmonic mean                             │       │
│  │                                                              │       │
│  │  OUTPUT: conformance_results.json, conformance_table.csv     │       │
│  └──────────────────────────┬───────────────────────────────────┘       │
│                             │                                           │
│                             ▼                                           │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │ STEP 5 — DFG Analysis & Reporting  [PM4PY + MARKDOWN]        │       │
│  │                                                              │       │
│  │  • Directly-Follows Graph (frequency + performance)          │       │
│  │  • Top patterns identification                               │       │
│  │  • Markdown report generation                                │       │
│  │  • Visualization: heatmap, timeline, dashboard               │       │
│  │                                                              │       │
│  │  OUTPUT: pm_report.md, dfg_*.csv, figures/*.png              │       │
│  └──────────────────────────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────────────────┘