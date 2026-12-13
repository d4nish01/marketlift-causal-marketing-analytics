# Architecture

![Architecture](../reports/figures/00_architecture.png)

## Design principle

The pipeline is a chain of artefacts, not a chain of function calls. Each layer writes files that the
next layer reads, and every report, figure and dashboard reads those files. That is what makes the
numbers reproducible and auditable: a reader can trace any figure back to the Parquet or JSON that
produced it, and no number is typed by hand into a report.

## Layers

1. **Source.** Raw CSV committed with its MD5. Ingestion fails on a checksum mismatch, so a silent
   data swap is impossible.
2. **Ingestion and validation.** Schema, integrity, arm-balance, outcome-consistency and
   covariate-balance checks run before any analysis. Failures raise; they do not warn.
3. **Analytics.** DuckDB tables and views (dimension/fact split, customer 360, RFM-style scoring with
   window functions, Pareto concentration, experiment readout) plus EDA tables and figures.
4. **Modelling.** Response models and causal learners, checkpointed per model so the pipeline can run
   on modest hardware. Evaluation reads only the held-out split.
5. **Decision.** Policy value with inverse-propensity weighting, budget curves, sensitivity grid.
6. **Delivery.** Streamlit dashboard, Excel workbook, Markdown reports and the interview pack.

## Data flow

```
hillstrom.csv
   │  checksum + validation
   ▼
customers.parquet ──► marketlift.duckdb ──► reports/tables/*.csv
   │                                             │
   ├─► scores_predictive.parquet ─┐              │
   │                              ├─► scores_uplift.parquet ─► policy_results.json
   └─► uplift_runs/*.npz ─────────┘                              │
                                                                 ▼
                                        reports/figures, Excel workbook, dashboard
```

## Runtime

The reference run was produced on a single-core Linux container: ingest and SQL under two seconds,
EDA and statistics under ten, model tuning checkpointed across several short runs (LightGBM ~80s,
XGBoost ~50s, Random Forest ~6s with a fixed configuration, causal forest ~27s). The full pipeline
runs end to end in roughly ten minutes on that machine, and much faster on a multi-core machine.

## Failure modes handled explicitly

* Missing or corrupted raw file: checksum error, no silent regeneration.
* Validation failure: pipeline stops before modelling.
* Missing model checkpoint: the finalising stage names the model that needs to run.
* Missing pipeline artefacts in the dashboard: the app shows an instruction instead of a number.
