# BUILD_STATUS

_Last updated: 7 Dec 2026. Build environment: Linux, Python 3.13.18, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1,
pyarrow 26.0.1, mlflow 3.18.0, streamlit 1.68.0, plotly 7.2.0, fastapi 0.165.2, pyspark 4.3.0 (local), Java 21.
**No Databricks workspace, CLI or credentials were available.**_

Legend: **✅ Verified** = executed and checked in the build environment · **🟡 Implemented, not verified on
Databricks** = code/config written against public APIs, not run on a workspace · **⛔ Blocked** = needs access we did not have.

## Definition of done

| Item | Status | Evidence |
|---|---|---|
| Synthetic retail data generated | ✅ | 10,030 customer rows (incl. 30 injected dups), 502 products, 100,079 lines, 20 stores, 6,162 inventory, 5,247 returns, 108,544 events; reproducibility test |
| Data processed through layers | ✅ local · 🟡 Delta/UC | landing → bronze → silver → gold → ml → serving → monitoring (Parquet locally); Spark store path tested on local Spark 4.3 with Parquet tables |
| DQ issues detected and handled | ✅ | 30 Bronze rules: 20 PASS / 10 WARN / 0 FAIL; 19/19 Silver PASS; 645 lines quarantined with reasons; gate-stop test |
| Features calculated correctly | ✅ | RFM values test; leakage test; decay test |
| Multiple approaches trained | ✅ | popularity, association, ALS (8-point grid), hybrid (7 weight sets) |
| Metrics from held-out data | ✅ | validation (2,784 customers) + test (5,991) windows; formulas unit-tested against worked examples |
| MLflow experiments recorded | ✅ local (SQLite) · 🟡 Databricks tracking | parent + nested runs with params, periods, dataset version, metrics, durations, artefacts |
| Model persisted and versioned | ✅ local registry · 🟡 Unity Catalog registry | `cross_sell_recommender` v1, v2, alias `@champion`; version tags; approval CLI |
| Batch recommendations generated | ✅ | 100,000 rows for 10,000 customers, 9/9 output checks PASS, 16 s |
| On-demand inference via verified serving path | ✅ local REST (MLflow protocol) · ⛔ Databricks Model Serving | 12/12 scenarios pass (valid, strategy override, batch, registered-no-history, unknown, missing id, invalid/too-large top_k, bad strategy, empty, malformed) + latency p50 170 ms / p95 197 ms; endpoint deploy script not executed |
| App shows actual outputs | ✅ local · 🟡 Databricks Apps | all 8 pages execute headlessly (AppTest) and were screenshot-reviewed; live generation + strategy comparison tested |
| Select customer, get relevant recs | ✅ | Studio live mode; walkthrough for C000017 |
| Business rules applied correctly | ✅ | contract/rules tests (owned, inactive, out-of-stock, category restriction, diversity, Top-K) |
| Business activation simulated | ✅ | 7,233-customer simulated audience, messages_sent = 0; live mode raises (tested) |
| Monitoring captures actual results | ✅ | pipeline_runs, dq_results, reconciliation, drift (actual + labelled simulated), batch_metrics, output_validation, serving_tests |
| Pipeline can be rerun | ✅ | idempotent batch rerun test; repeated full runs reproduce identical metrics |
| Source replaceable via adapter | ✅ | `alt_schema_demo` (CSV, renamed columns) runs through Silver/Gold in tests |
| Automated tests pass | ✅ | **60 passed** (see below) |
| Documentation | ✅ | README + 13 docs (2 generated from data) |
| Databricks bundle / Lakeflow Jobs | 🟡 | `databricks.yml`, 4 jobs, app, schemas; YAML parses; wheel builds and runs from a clean venv; `bundle validate` ⛔ (no CLI/auth) |
| Databricks notebooks | 🟡 | 14 source notebooks; Python syntax checked; not executed on a cluster |

## Test results

Command: `python -m pytest tests -v` (after `python -m rcsi.pipeline --config demo --job all`)

```
tests/integration/test_app_pages.py ........ (8 pages) + studio live generation        9 passed
tests/integration/test_pipeline_e2e.py  full pipeline, DQ detection, registry, idempotent
                                        rerun + prediction drift, REST API, quality gate,
                                        alternative source schema                       7 passed
tests/smoke/test_cli_smoke.py           CLI jobs as subprocess, bad stage, Spark store  3 passed
tests/unit/*                            config/adapter 6, generator 6, engine/contract 12,
                                        features/splits 5, metrics/drift 4, models 4,
                                        quality/silver 5                                41 passed
================== 60 passed, 13 warnings in 70.00s ==================
```
Warnings are third-party (MLflow type-hint and integer-schema hints, pyspark deprecations).

## Recorded pipeline run (demo config)

| Stage | Duration | Result |
|---|---|---|
| generate_data | 16.6 s | 100,079 lines |
| ingest_bronze | 0.2 s | 230,584 rows |
| assess_bronze | 0.9 s | 20 PASS / 10 WARN |
| prepare_silver | 0.7 s | 672 quarantined (all entities), 531 duplicates |
| features | 3.9 s | 277,779 Gold rows |
| train_evaluate_register | 125–129 s | champion **hybrid**, val NDCG@10 0.1330, test 0.1323 |
| batch_inference | 16–18 s | 100,000 signals, coverage 100%, 93% personalised |
| activation | 1.1 s | 7,233 customers (simulated) |
| monitoring | 0.2 s | actual: recency_days PSI 0.41 ALERT (Oct→Dec seasonality), frequency WARN, rest OK; prediction drift v1→v2 0.0; simulated scenario: 5 ALERTs as designed |

## Issues found and fixed during the build (for transparency)
* Hybrid initially tied popularity (0.112 vs 0.112 val NDCG): widened the hybrid weight grid (selection still on
  validation only) → 0.133. Data generator was not changed to favour models.
* Hybrid explanations initially labelled popularity-driven items as "collaborative filtering"; fixed to cite the
  dominant component, with a test that enforces it.
* FastAPI request typing (422s), chart legend/title overlap, page-level theme registration — fixed and re-tested.

## Known limitations
See `docs/executive_summary.md#known-limitations`. Key: synthetic behaviour; single-node ALS; snapshot history in the
served model; best hybrid weights at grid edge; online latency not optimised; availability rule off in back-tests.

## Blockers / unresolved dependencies
1. **Databricks workspace access** (⛔) — needed to verify: bundle validate/deploy, serverless wheel tasks, Delta
   writes to UC, UC model registry, Model Serving build + latency + scale-to-zero, Databricks App runtime, SQL
   warehouse reads, grants. First step on access: run `notebooks/00_environment_setup`.
2. Catalog creation rights or a pre-created catalog.
3. Client data discovery (for any real-world conclusion).

## Remaining tasks (post-POC)
Verify on Databricks (above) · online feature lookup for fresh history · extend hybrid grid · Spark scale path ·
alerting · CI/CD for the bundle · pilot experiment design.
