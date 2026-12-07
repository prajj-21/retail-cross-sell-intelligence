# Knowledge transfer — how every module works

Each module answers the same eleven questions: **(1)** What is it? **(2)** Why needed? **(3)** Inputs **(4)** Processing
**(5)** Outputs **(6)** Next component **(7)** Concepts **(8)** Why this approach **(9)** Alternatives **(10)** Limitations
**(11)** What changes with client data. For one customer traced through all of it with real records, read
[`customer_walkthrough.md`](customer_walkthrough.md).

---

## 1. Synthetic data generator — `data_generator/`
1. A reproducible simulator of a fashion retailer: customers, products, stores, inventory, returns, engagement, transactions.
2. Client data is unavailable; we need data with *realistic structure* to build and prove the platform.
3. `synthetic` config: volumes, seed, dates, cold-start shares, defect rates.
4. Hidden personas (budget, premium, frequent, seasonal, fashion enthusiast, inactive) set order counts, timing, price segment, discount sensitivity and channel. Each order picks an *anchor* product from the customer's style preference × seasonality; complementary items are added from a hidden complement graph (shirt→trousers/belt, sneakers→socks, handbag→wallet, kurta→earrings/dupatta); complements not bought become "pending needs" that may anchor a later order (cross-sell over time); replenishables are re-bought (repeat purchase); long-tail popularity, brand loyalty, launches and discontinuations apply. Then controlled defects are injected and logged.
5. `landing.*` source tables + `landing.synthetic_truth_*` (never ingested) + `synthetic_injection_log`.
6. Source adapter.
7. Simulation, seeded randomness, Zipf long tail, seasonality, cold start.
8. Behaviour-driven, so models have real signal to find and the EDA tells a coherent story; seeded so results are reproducible (tested).
9. Purely random data (no signal); open retail datasets (licence/branding issues; not the client's domain).
10. It encodes our assumptions; models can partly rediscover what we built in. Results do not transfer to real data.
11. Not used — `source.type` becomes `delta` or `files`. Kept for tests and demos.

## 2. Data contracts & source adapter — `src/rcsi/data/contracts.py`, `source_adapter.py`
1. A standard internal schema per entity, and an adapter that maps any source onto it.
2. Decouples everything downstream from the source system.
3. `source.type`, `source.tables`, `source.column_mapping`.
4. Read each entity → rename columns (contract ← source) → check required columns (actionable error with closest-match hints) → keep contract columns → add `_source_system, _ingested_at, _run_id`.
5. `bronze.<entity>` (values untouched).
6. Quality assessment.
7. Data contracts, schema-on-read, lineage.
8. Configuration instead of code changes — proven by `alt_schema_demo.yaml` (different names, CSV files) running the same pipeline.
9. Hard-coded ETL per source; dbt models; Lakeflow Connect for ingestion (complementary, not a replacement).
10. Renames only — value transformations (e.g. codes → labels) belong in Silver and may need per-source logic.
11. Fill `client_template.yaml`; add value mappings in Silver if codes differ.

## 3. Data quality framework — `src/rcsi/quality/`
1. Reusable profiling + rule engine + gate.
2. Bad data produces confident, wrong recommendations; failures must be visible and stop processing when critical.
3. Bronze (or Silver) tables, thresholds by severity.
4. Profile columns (nulls, cardinality, ranges, percentiles, top values). Evaluate ~30 rules (nulls, uniqueness, exact duplicates, FK integrity, quantity/amount validity, amount consistency, date validity, category spelling, completeness, freshness). Status PASS / WARN (≤ threshold) / FAIL; a broken rule counts as failure, never skipped.
5. `monitoring.dq_results`, `monitoring.data_profile`; `QualityGateError` on a critical FAIL.
6. Silver preparation (only if the gate passes).
7. Data observability, severity thresholds, fail-fast.
8. Lightweight, transparent, testable, no extra service.
9. Lakeflow Declarative Pipelines expectations; Lakehouse Monitoring; Great Expectations — good production options.
10. Batch-only; no anomaly detection on volumes over time.
11. Re-baseline thresholds with data owners; add client-specific rules (e.g. valid store formats, price bands).

## 4. Silver preparation — `src/rcsi/data/prepare.py`
1. Bronze → typed, clean, standardised Silver with quarantine and reconciliation.
2. One trusted version of each entity.
3. Bronze tables.
4. Cast to contract types; drop exact duplicates; quarantine invalid rows (null/unknown keys, invalid dates, non-positive quantity, negative amount) with a reason; canonicalise category spellings (most frequent variant of a normalised key); de-duplicate keys; derive price segment if missing; default missing geography; check FK of optional entities.
5. `silver.*`, `silver.quarantine_*`, `monitoring.reconciliation` (bronze = silver + duplicates + quarantined; stage fails otherwise).
6. EDA, features.
7. Medallion architecture, quarantine pattern, reconciliation.
8. Nothing is deleted silently; every row is accounted for.
9. Dropping bad rows; imputing — hides problems.
10. Category canonicalisation assumes the majority spelling is correct.
11. Add client code mappings, SCD handling for product/customer changes.

## 5. Exploratory data analysis — `src/rcsi/analysis/eda.py`
1. Reusable analytical tables + computed insight text.
2. Model choices must be justified by data characteristics.
3. Silver.
4. KPIs, monthly trend, category revenue & seasonality, long tail, frequency/recency/spend, basket size, repeat behaviour, category/subcategory co-occurrence, store/channel, sparsity, cold start.
5. `gold.eda_*`, `gold.eda_insights` (what / why / how / result / implication, generated from the numbers).
6. App pages; model design.
7. Descriptive analytics, lift, sparsity.
8. Tables are reused by the app; text cannot drift from data.
9. Notebook-only charts — not reusable, easily stale.
10. Descriptive, not causal.
11. Same code; findings (and implications) will differ.

## 6. Feature engineering — `src/rcsi/features/`
1. Point-in-time customer, product, affinity and interaction features + association tables.
2. Models and monitoring need consistent, leakage-free inputs.
3. Silver + cutoff `as_of`.
4. Filter every source to `< as_of`; compute RFM/behaviour, decayed category affinity, decayed interaction strength (purchases − returns + engagement), product popularity/returns/availability.
5. `gold.customer_features` (reference + current snapshots), `product_features`, `customer_category_affinity`, `customer_product_interactions`, `product_associations`, `category_associations`, later `training_dataset`, `evaluation_dataset`.
6. Training, drift monitoring, app.
7. Point-in-time correctness, exponential decay, implicit feedback.
8. Leakage is the most common reason offline results do not hold up; tests enforce the cutoff.
9. Databricks Feature Engineering in UC with point-in-time lookups — natural production upgrade.
10. Availability is a current snapshot (not point-in-time).
11. Add attributes (size, colour, occasion, margin); confirm decay half-life.

## 7. Popularity baseline — `models/popularity.py`
1. Most-bought products in the last 90 days, global and per region × age group.
2. Minimum benchmark and cold-start fallback.
3. Pre-cutoff transactions, customer region/age.
4. Count distinct buyers per product; normalise; exclude owned products.
5. Scored candidates.
6. Engine; evaluation.
7. Baselines, fallback.
8. Strong and cheap — on this data it beat pure ALS.
9. Trending (velocity) popularity; store-level popularity.
10. Same items for everyone; low coverage (4%).
11. Add store/region and channel-specific popularity.

## 8. Association rules — `models/association.py`
1. Market basket analysis: item → complementary item rules.
2. The most direct, explainable cross-sell signal.
3. Pre-cutoff orders as baskets; customer history.
4. Exact pairwise support/confidence/lift at product and subcategory level; drop blocked category pairs; score customer candidates by recency-weighted confidence; keep the strongest rule as evidence.
5. Scored candidates + evidence (antecedent, confidence, lift, purchase date).
6. Engine (reasons), hybrid.
7. Support, confidence, lift (see algorithm_explanation.md for the worked example).
8. Transparent and trusted by merchandisers; subcategory back-off handles the long tail.
9. FP-Growth for longer itemsets; sequential rules (A then B later).
10. Needs ≥1 purchase; product-level rules are sparse.
11. Tune thresholds; agree blocked pairs with merchandising; consider sequence rules across orders.

## 9. ALS collaborative filtering — `models/als.py`
1. Implicit-feedback matrix factorisation.
2. Captures similarity patterns no hand-written rule would find.
3. Interaction strengths only (no customer attributes).
4. Confidence matrix C = 1 + α·strength; alternating closed-form solves for user and item factors; score = dot product; owned masked.
5. User/item factors, top-N candidates.
6. Engine, hybrid.
7. Latent factors, implicit feedback, regularisation.
8. Industry-standard for implicit data; factors are tiny and servable.
9. Spark ALS (scale), BPR, LightFM, two-tower networks.
10. Cold start; weaker than popularity alone here; no per-item explanation.
11. Re-tune on real data; Spark ALS at scale.

## 10. Hybrid — `models/hybrid.py`
1. Weighted blend of normalised ALS, association, popularity and category-affinity scores over the union of candidates.
2. Each signal is partial; together they performed best (validation-selected, held on test).
3. Fitted components + affinity.
4. Union candidates → per-customer normalisation → weighted sum → top-N; weights tuned on validation.
5. Scored candidates with per-component contributions.
6. Engine.
7. Score fusion, candidate union.
8. Simple, explainable, fast.
9. Learned re-ranker (GBDT) on component scores + features.
10. Linear; best weights at the grid edge.
11. Re-tune; consider a learned re-ranker with real data.

## 11. Evaluation & selection — `evaluation/`, `models/training.py`
1. Temporal hold-out evaluation, tuning, selection with guardrails.
2. Proves (on this data) whether personalisation beats the baseline, fairly.
3. Silver at three cutoffs.
4. Ground truth = new-to-customer products in the window; same population/K/rules for all; tune & select on validation; report test; segments warm/light/cold.
5. `ml.model_evaluation`, `ml.tuning_results`, `ml.model_selection`, MLflow runs.
6. Registration.
7. Precision/Recall/NDCG/MAP/Hit@K, coverage, diversity, temporal splits.
8. Selection on validation keeps the test window honest.
9. Random splits (leak), leave-one-out (unrealistic).
10. Offline ≠ online impact.
11. Same protocol; add business metrics (margin-weighted hits) and an online A/B test.

## 12. MLflow & registry — `common/mlflow_utils.py`, `models/registry.py`
1. Tracking of every run, packaging of the deployable bundle, versioning, aliasing, approval.
2. Reproducibility, audit, rollback.
3. Fitted bundle, metrics, params.
4. Log pyfunc + signature + requirements + code; register; set `@champion` (or `@challenger` + manual promotion).
5. Model versions with tags.
6. Batch and online inference load `models:/<name>@champion`.
7. Experiment tracking, model registry, aliases.
8. Native on Databricks (UC registry); local SQLite for development.
9. Stages (deprecated in favour of aliases).
10. Local registry is per-machine.
11. Point to the client UC catalog; enable manual approval.

## 13. Recommendation engine — `inference/engine.py`
1. Policy layer between models and consumers.
2. Merchandising rules change more often than models; explanations must be consistent.
3. Bundle, customer IDs, strategy, Top-K.
4. Steps 1–12 (identify, history, candidates, scores, rules, dedupe, availability, diversity, rank, Top-K, reasons, contract).
5. Output-contract rows (+ exclusions log).
6. Batch table, REST response, app.
7. Candidate generation vs ranking, business rules, explainability.
8. Model-agnostic and testable.
9. Rules inside models (couples policy to retraining).
10. Rules are global, not per-campaign.
11. Add client rules (size availability, margin floors, brand exclusivity).

## 14. Batch inference — `inference/batch.py`
1. Scores all customers with `@champion`, validates, publishes.
2. Campaign-scale signals.
3. Registered model, Silver customers.
4. Load model → engine → 9 output checks → write latest + history → exclusion & batch metrics.
5. `serving.recommendations`, `recommendations_history`, `monitoring.batch_metrics`, `output_validation`, `rule_exclusions`.
6. Activation, app, monitoring.
7. Output contracts, validation before publish.
8. Never publish unvalidated output.
9. Spark `mapInPandas` at scale.
10. Single process.
11. Partition by customer at scale.

## 15. Online serving — `serving/`
1. Per-request model execution behind the MLflow scoring protocol.
2. Real-time touchpoints (app, POS, call centre).
3. `{customer_id, top_k?, strategy?}`.
4. Validate → engine → JSON.
5. Ranked recommendations with scores and reasons; 400 on invalid input.
6. Consumers.
7. Model Serving, scale-to-zero, request validation.
8. Same artifact as batch; no Spark in the container.
9. Serving precomputed results from a key-value store (faster, staler).
10. Snapshot history; ~170 ms p50 in-process; Databricks deployment not verified here.
11. Online feature lookup for fresh history; load test.

## 16. Application — `app/`
1. Eight-page Streamlit app for the demonstration.
2. Makes the pipeline visible and explainable to every audience.
3. Lakehouse tables, MLflow, registered model.
4. Reads only pipeline outputs; live inference through the registered model.
5. Pages: overview, data, intelligence, ML, studio, activation, monitoring, architecture.
6. Users.
7. Databricks Apps, SQL warehouse access, caching.
8. Fast to build, Python-only team.
9. AppKit/React (richer, more effort); AI/BI dashboards (no live inference).
10. Not multi-user hardened.
11. Swap config; vendor package with `package_app.sh`.

## 17. Activation simulation — `activation/simulator.py`
1. Audience builder, message rendering, Reverse-ETL payload preview.
2. Shows how signals become business actions.
3. Published recommendations, consent, history.
4. Filter by rank/score/category/source/eligibility; render templates with the anchor purchase; build payload.
5. `serving.activation_audience`, `monitoring.activation_log` (messages_sent = 0).
6. Business review.
7. Reverse ETL, consent, hold-out testing.
8. Safe by construction (`live` raises).
9. Direct CRM integration — requires authorisation.
10. No frequency capping or control group yet.
11. Client consent model, channel integration, experiment design.

## 18. Monitoring & drift — `monitoring/drift.py`, `common/runtime.py`
1. Run logs, DQ trend, feature/prediction/coverage drift, serving tests.
2. Detect changes that invalidate the model; prove what ran.
3. Feature snapshots, batch history, logs.
4. PSI and JS divergence vs thresholds; simulated scenario labelled separately.
5. `monitoring.*`.
6. Retraining decision.
7. Data/feature/prediction drift; concept drift (not claimed).
8. Transparent and cheap.
9. Databricks Lakehouse Monitoring / inference tables.
10. Snapshots only; no alert routing.
11. Schedule the monitoring job; wire alerts.

## 19. Orchestration — `pipeline.py`, `resources/*.yml`, `databricks.yml`
1. Stage registry + four Lakeflow Jobs + a bundle.
2. Repeatable, dependency-aware execution.
3. Config, run id.
4. Each job task runs one idempotent stage of the wheel; shared run id; retries for transforms only.
5. Tables + run logs.
6. —
7. DAGs, idempotency, Declarative Automation Bundles.
8. One code path for laptop, notebooks and jobs.
9. Lakeflow Declarative Pipelines for Bronze/Silver (good fit later).
10. Bundle not validated on a workspace in this build.
11. Add a `client` target and service principal.
