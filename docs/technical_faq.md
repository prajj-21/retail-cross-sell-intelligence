# Technical FAQ (for senior architects)

Answers cite the implementation and the recorded run (synthetic data).

**Why these algorithms?**
They cover the three distinct signals in retail cross-sell, from simplest to most personalised: what sells
(popularity), what is bought together (association rules — directly encodes complementarity and gives
human-readable reasons), and what similar customers buy (implicit ALS). A hybrid tests whether combining them
helps. All are cheap, well understood and servable without Spark. Deeper models (sequence, two-tower) were not
justified without real data volume. See `algorithm_explanation.md` — "Alternatives considered".

**How do we know the recommendations are relevant?**
Offline: chronological hold-out — models only see data before 2 Oct 2026 and are scored on what customers bought
for the first time in the following 60 days (repeat purchases excluded). Hybrid NDCG@10 0.132 vs 0.117 baseline,
hit rate 0.43 vs 0.40, selected on a separate validation window. Qualitatively, explanations cite real rules
(e.g. Shirts → Trousers, lift 7×). On synthetic data this proves the *method*; real relevance needs real data and
a controlled campaign.

**How do we prevent data leakage?**
(1) Every feature takes an `as_of` cutoff and filters all sources strictly before it — a unit test adds future
transactions and asserts identical features. (2) Chronological validation/test windows; selection uses validation
only. (3) Current-state data (inventory, active status) is excluded from back-testing. (4) Hidden synthetic personas
never leave `landing.synthetic_truth_*` — a test asserts they are absent from source tables.

**How will this scale?**
Today: pandas/NumPy on one node; full demo pipeline ≈ 3–4 minutes for 100k lines; batch scoring 10k customers ≈ 16 s.
Scale path (LLD): PySpark for Silver/Gold, Spark ALS / FPGrowth, `mapInPandas` batch scoring over customer
partitions, ANN retrieval for large catalogues. Storage, contracts, engine, evaluation and serving interfaces do not change.

**How do we handle new customers?**
No purchase history → segment popularity (region × age group, known at registration), topped up with global
popularity; unknown IDs → global popularity. The output marks them `recommendation_source = fallback` with an
honest reason. Measured separately as the "cold-start" segment (test NDCG@10 0.094).
New products inherit complementary relationships through subcategory-level rules.

**Why do we need MLflow?**
Reproducibility and governance: every run's parameters, data version, periods, metrics and artefacts are recorded;
the deployable bundle is versioned in Unity Catalog with a signature and pinned dependencies; `@champion` decouples
consumers from version numbers; rollback = move the alias; approval is recorded on the version.

**How does online inference work?**
The registered pyfunc bundles the engine, the ALS factors, rules and reference tables. Model Serving (or the local
FastAPI fallback with the same protocol) receives `{"customer_id","top_k","strategy"}`, validates it, generates and
scores candidates, applies rules and returns ranked items with reasons — real per-request computation, not a
lookup. Locally: 12/12 tests pass, p50 ≈ 170 ms. Caveat: purchase history is a training-time snapshot; production
should fetch fresh history from an online store. Databricks endpoint deployment was not executed in this build.

**What happens when actual client data arrives?**
Map tables/columns in `client_template.yaml`; the adapter validates the contract. DQ, Silver, features, evaluation,
engine, registry, serving, app and jobs are reused. Thresholds, features, business rules, hyper-parameters and the
model choice must be re-validated on the real data (`client_onboarding.md`). Proven by `alt_schema_demo.yaml`, which
runs the pipeline on CSV files with completely different column names.

**Can we replace the ML algorithm?**
Yes. Implement `Recommender` (`fit`, `candidates`, `save/load`, `params`), add it to the bundle and `models.enabled`.
Evaluation, selection, engine rules, explanations (via evidence columns), output contract, serving and app are unchanged.

**How do we measure actual business impact?**
Only with an experiment: randomly hold out a control group, activate the treatment group for a fixed period, compare
incremental revenue/margin per customer (plus unsubscribe/complaint rates). Offline metrics choose which model to
test; they cannot quantify uplift. The activation payload already carries model version and campaign id for attribution.

**What is the difference between this POC and production?**

| Area | POC | Production |
|---|---|---|
| Data | synthetic, batch | client sources, incremental, SLAs |
| Features | snapshot tables | Feature Engineering in UC + online serving |
| Training | single node, manual/scheduled job | scheduled retraining with champion/challenger gates |
| Serving | local service verified; endpoint script | endpoint with autoscaling, inference tables, load-tested |
| Activation | simulation | governed Reverse-ETL, consent, frequency caps, hold-out groups |
| Monitoring | tables + app | alerts, Lakehouse Monitoring, on-call |
| Security | least-privilege design | security review, service principals, secret scopes, audit |
| CI/CD | tests + bundle | pipelines deploying bundles per environment |

**Is the score a probability?** No — a relative ranking score within a customer's list, in (0, 1]. Calibrating to
purchase probability would need a separate calibration model on real outcomes.

**Why does popularity win "category hit rate"?** Best-sellers span many categories, so a popularity list touches
more *new categories* — while hitting fewer specific products. Personalised lists concentrate on the customer's
complementary needs (lower diversity, higher precision).

**Why single-node NumPy ALS rather than Spark ALS?** Same objective and hyper-parameters; produces factors that can
be served in a plain Python container; trains in ~3 s here. Swap to Spark ALS for client scale and export the factors.

**What was not verified?** Anything requiring a workspace: bundle validation/deploy, Delta writes to UC, UC model
registry, Model Serving, Databricks App runtime. See `BUILD_STATUS.md`.
