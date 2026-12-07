# Low-level design

## Repository layout (and deviations from the suggested structure)

```
configs/            demo.yaml · smoke_test.yaml · client_template.yaml · alt_schema_demo.yaml
data_generator/     catalog.py (taxonomy, hidden complement graph, personas) · generate_*.py
src/rcsi/           importable package (installed as a wheel on Databricks)
  common/           config (extends + ${ENV:default}) · storage (TableStore) · runtime (run ids, task logging) · mlflow_utils
  data/             contracts.py (internal data contracts) · source_adapter.py (→ Bronze) · prepare.py (→ Silver)
  quality/          framework.py (profiling, rules, gate) · rules.py (rule catalogue) · assessment.py
  analysis/         eda.py (gold.eda_* + insights)
  features/         build.py (point-in-time features) · gold.py (Gold tables)
  models/           base · popularity · association · als · hybrid · bundle (deployable unit) · training · registry
  evaluation/       metrics.py · ground_truth.py
  inference/        engine.py (rules, ranking, reasons) · batch.py
  serving/          pyfunc_model.py · api.py (local REST) · databricks_endpoint.py · serving_tests.py
  activation/       simulator.py
  monitoring/       drift.py
  pipeline.py       stage registry + jobs + CLI (entry point `rcsi-pipeline`)
notebooks/          00–12 + 99_bootstrap (Databricks source notebooks; thin wrappers)
app/                Streamlit app (app.py, views/, components/, services/, app.yaml, .streamlit/)
resources/          Lakeflow job YAMLs, app, schemas (bundle resources)
scripts/            run_demo.sh · test_serving.py · customer_walkthrough.py · make_alt_schema_source.py ·
                    generate_data_dictionary.py · package_app.sh
tests/              unit/ · integration/ · smoke/
docs/               this documentation
```

Deviations, with reasons: (1) code lives in `src/rcsi/` (a proper package) rather than flat `src/<module>` so it can be
built as a wheel for serverless jobs and copied into the MLflow model as `code_paths`; (2) `analysis/` added for EDA;
(3) notebooks 06/07/08 share one training stage (tuning, evaluation, selection and registration must use the same
fitted objects) — 07 and 08 are read/approve notebooks; (4) `alt_schema_demo.yaml` and `scripts/` added for the
decoupling proof and documentation generation.

## Key interfaces

```python
TableStore.read(layer, name) -> DataFrame;  write(df, layer, name, mode="overwrite"|"append")
    LocalParquetStore | DatabricksSparkStore (Delta, UC) | DatabricksSqlStore (read-only, app)
RunContext.task(name)  # context manager -> monitoring.pipeline_runs row (status, duration, rows, error)
Recommender.fit(TrainingData) / candidates(customer_ids, top_n, owned) / save(dir) / load(dir) / params
ModelBundle(products, customers, history, category_affinity, popularity, association, als, hybrid_weights, rules, meta)
RecommendationEngine(bundle).recommend(ids, strategy, top_k, apply_availability, apply_inactive, run_id,
                                       model_version, return_exclusions) -> output-contract DataFrame
CrossSellRecommenderModel (mlflow.pyfunc): predict(DataFrame[customer_id, top_k?, strategy?])
```

## Compute design: why pandas on a single node, and the scale path

At POC volume (100k lines, 10k × 500 matrix) every stage runs in seconds on one node; total end-to-end
≈ 3 minutes, dominated by the 8-point ALS grid plus 3 refits. pandas/NumPy also makes the model **servable**
without Spark. Spark is used for I/O (Delta tables in Unity Catalog) via `DatabricksSparkStore`.

| Data size | Change |
|---|---|
| ≤ ~5M lines, ≤ 50k products | as is (serverless driver memory) |
| larger | Silver/Gold transformations → PySpark (same contracts); association counting → Spark self-join or `FPGrowth`; ALS → `pyspark.ml.recommendation.ALS(implicitPrefs=True, rank, regParam, alpha)` and export `userFactors`/`itemFactors` to the bundle's `factors.npz` format; batch scoring → `mapInPandas` over customer partitions using the same engine |
| very large catalogues | approximate nearest-neighbour retrieval (e.g. Vector Search) for ALS candidates |

## Recommendation output contract (`serving.recommendations`)

`recommendation_id, customer_id, recommended_entity_id, entity_type, product_name, category, subcategory, brand,
price, recommendation_score, recommendation_rank, recommendation_reason, reason_code, recommendation_source,
model_name, model_version, generated_at, valid_until, run_id, is_eligible` — identical for every strategy.

**Score semantics:** relative ranking score in (0, 1] within one customer's list (model items: score ÷ customer max;
fallback items scaled strictly below the lowest model item). Monotonic with rank. **Not a probability**; not
comparable across customers. `is_eligible` = customer has WhatsApp consent AND product active AND in stock.

## Business rules (config `recommendation.*`)

exclude purchased · exclude inactive · require availability · excluded categories · excluded brands ·
blocked category pairs (removed from association rules) · max per subcategory (diversity) · Top-K · validity days.
Every excluded candidate is logged with its reason (`monitoring.rule_exclusions`, Studio "exclusions" panel).

## MLflow lifecycle

experiment → parent run per training → nested tuning/model runs → champion bundle logged as pyfunc with signature
(input: customer_id required; top_k, strategy optional), input example, pinned requirements, `code_paths=rcsi`
→ registered (`<catalog>.ml.cross_sell_recommender` in UC; `cross_sell_recommender` locally) → alias `@champion`
(or `@challenger` when `mlflow.require_manual_approval: true`, promoted by `python -m rcsi.models.registry --promote N --approver X`).
Version tags: `default_strategy`, `dataset_version`, `validation_ndcg_at_10`, `approved_by`.

## Serving architecture

* **Databricks Model Serving** (`rcsi.serving.databricks_endpoint deploy`): served entity = UC model version,
  workload Small, scale-to-zero on. Request: `{"dataframe_records":[{"customer_id":"C000017","top_k":5}]}`.
  The container needs only pandas/numpy/scipy/pyarrow — the ALS factors, rules and reference tables travel inside
  the model artifact. *Not deployed in this build (no workspace).*
* **Local fallback** (`python -m rcsi.serving.api`): FastAPI app that loads the same registered model and speaks the
  same protocol; tested functionally and for latency.
* **Genuine online inference vs lookup:** both paths execute candidate generation, scoring, rules and ranking per
  request. The app's "Precomputed batch results" mode is a lookup and is labelled as such.
* **Freshness caveat:** history is a training-time snapshot. Production: read recent purchases from an online
  store (Lakebase synced table / feature serving) at request time and pass them to the engine.

## Orchestration

Four Lakeflow Jobs (`resources/*_job.yml`), serverless, one wheel task per stage, shared `{{job.run_id}}`:
setup → training (+ endpoint deploy) → inference (+ activation) → monitoring. Retries: 1 for idempotent
transforms, 0 for quality gates and training (a gate failure should not be retried blindly). Idempotency: derived
tables overwrite; logs append keyed by run id; batch output replaces `serving.recommendations` atomically and
appends to history. `notebooks/99_bootstrap_end_to_end` and `scripts/run_demo.sh` run everything once.

## Monitoring framework

| Monitor | Table | Method | Default thresholds |
|---|---|---|---|
| Pipeline execution | pipeline_runs | per-task status, duration, rows in/out, error | failure → job alert |
| Data quality | dq_results, data_profile | rules by severity | critical 5%, high 10%, medium 20% |
| Reconciliation | reconciliation | exact count balance | must reconcile, else stage fails |
| Feature drift | drift_results | PSI (numeric), JS (categorical) | PSI 0.10 / 0.25, JS 0.05 / 0.15 |
| Prediction drift | drift_results | PSI on scores, JS on recommended category mix, batch vs previous batch | same |
| Coverage | drift_results, batch_metrics | absolute drop | 0.10 |
| Output validation | output_validation | 9 contract/rule checks | any failure stops publication |
| Serving | serving_tests | 11 scenarios + latency profile | all must pass |

## Security & governance

* No secrets in code or config; `${ENV:default}` interpolation; Databricks auth via ambient identity / app
  service principal; `DATABRICKS_TOKEN` only from the environment for remote tests.
* Synthetic, pseudonymous IDs; no names, phone numbers or emails are generated; WhatsApp consent is a boolean.
* Unity Catalog: one catalog, seven schemas; recommended grants in deployment_guide.md (least privilege: app SP
  gets SELECT on gold/ml/serving/monitoring only).
* Audit: every run/task, DQ result, model version (dataset version + params) and activation simulation is logged.
* Activation cannot send: `live` mode raises `ActivationModeError`.

## What is reusable vs. needs rework for client data

| Reusable as is | Needs client-specific work |
|---|---|
| contracts, adapter, storage, run logging, DQ framework, Silver logic, reconciliation, evaluation protocol & metrics, model interfaces, engine & rules framework, output contract, MLflow/registry flow, serving wrapper, monitoring, app, jobs, tests | column mappings; DQ thresholds & extra rules; category hierarchy/canonicalisation; features (size, occasion, margin); complement definitions & blocked pairs; hyper-parameter grids; model shortlist; message templates, consent model, activation integration; performance at scale |
