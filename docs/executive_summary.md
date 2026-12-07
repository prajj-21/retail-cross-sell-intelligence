# Executive summary — Retail Cross-Sell Intelligence (POC)

> Independent internal proof of concept inspired by a fashion & lifestyle retail cross-sell use case.
> **Synthetic data only** — no client data, credentials or branding. All figures below were produced by the
> pipeline run recorded in `monitoring.pipeline_runs` (demo config, 7 Dec 2026) and are reproducible with
> `python -m rcsi.pipeline --config demo --job all` (fixed random seeds).

## Business problem

A fashion and lifestyle retailer wants to know **which complementary products each customer is likely to buy
next** — trousers or a belt after a shirt, socks after footwear, a wallet after a handbag, jewellery after
ethnic wear — and to turn that into **actionable, explainable marketing signals**.

| Term | Meaning | In scope? |
|---|---|---|
| **Cross-sell** | A *different, complementary* product (shirt → belt) | **Yes — the objective** |
| Upsell | A pricier version of the same need (shirt → premium shirt) | No |
| Repeat purchase | Buying the same product again (socks → same socks) | No — owned products are excluded and repeats are removed from the evaluation ground truth |
| Generic recommendation | "Popular items" for everyone | Only as baseline and cold-start fallback |

## What the POC demonstrates (working, not mocked)

1. **Realistic synthetic retail data** — 10,000 customers, 500 products, 100,079 order lines, 20 stores, 10
   categories, 12 months; persona-driven behaviour, hidden complement graph, seasonality, long tail, cold start,
   and **controlled data defects** (duplicates, null/invalid keys, bad quantities, inconsistent categories).
2. **Automated data assessment** — 30 rules on Bronze: 20 pass, 10 warn (every injected defect detected), 0 critical
   breaches; a critical breach stops the pipeline (tested).
3. **Medallion architecture** with full reconciliation — e.g. transactions: 100,079 Bronze = 98,936 Silver +
   498 duplicates + 645 quarantined (each with a reason).
4. **EDA and point-in-time features** — 10 data-driven analyses; leakage-safe features (tested).
5. **Four recommendation strategies** under one interface — popularity baseline, market-basket association rules,
   implicit-feedback ALS collaborative filtering, and a tuned hybrid.
6. **Honest temporal evaluation** — tune & select on a 30-day validation window, report on an untouched 60-day
   test window; everything logged to MLflow and registered with a `@champion` alias.
7. **Recommendation engine** separated from models — business rules (inactive, out-of-stock, owned, restricted
   categories/brands), diversity cap, Top-K and **evidence-based explanations**.
8. **Batch and online inference** from the same registered model; online path passes 12/12 functional and
   latency tests (local MLflow-protocol service).
9. **Activation simulation** — consent-aware audiences, message previews, Reverse-ETL payload preview; nothing sent.
10. **Monitoring** — run history, DQ trend, PSI/JS drift (actual + clearly labelled simulated scenario), output
    validation, serving tests.
11. **Enterprise demo app** (8 pages) reading only real pipeline outputs.

## Headline results (test window 2 Oct – 30 Nov 2026, 5,991 customers with history; synthetic data)

| Metric @10 | Popularity baseline | Association rules | ALS | **Hybrid (selected)** |
|---|---|---|---|---|
| NDCG | 0.117 | 0.114 | 0.096 | **0.132** |
| Hit rate | 0.396 | 0.391 | 0.325 | **0.432** |
| Recall | 0.158 | 0.158 | 0.129 | **0.179** |
| Precision | 0.051 | 0.050 | 0.039 | **0.056** |
| Catalogue coverage | 0.044 | 0.242 | 0.540 | **0.276** |

* The hybrid was **selected on the validation window** (NDCG@10 0.133 vs 0.112 baseline) and held its lead on the
  untouched test window (+13% NDCG, +9% hit rate vs popularity) while recommending **6× more of the catalogue**.
* The popularity baseline is strong on this data; pure ALS underperforms it. The hybrid wins by letting
  association rules and ALS decide *which complementary need* a customer has, with popularity breaking ties
  between products. This is a finding, not a tuning artefact: selection never saw the test window.
* Customers with ≤2 prior orders benefit most (test NDCG@10 0.145 vs 0.123).
* **These numbers say the pipeline measures relevance correctly. They do not predict real-world uplift.**

## Scope and exclusions

**In scope:** everything above, runnable locally end-to-end and packaged for Databricks (bundle, Lakeflow Jobs,
Databricks App, Model Serving deployment script).

**Excluded / not claimed:** real client data; revenue or conversion uplift; live messaging or CRM integration;
production SLAs, security review and load testing; continuous monitoring and automatic retraining; concept-drift
or performance-degradation claims (need post-campaign outcomes).

## Status of Databricks-specific components

No Databricks workspace was available during the build. The Databricks paths (Delta via Spark, UC registry,
Model Serving, Lakeflow Jobs, Databricks App) are implemented against public APIs and the Spark storage path was
exercised on a local Spark 4.3 session, but **they have not been deployed or run on a workspace**.
`BUILD_STATUS.md` marks each item as *verified locally*, *implemented — not verified on Databricks*, or *blocked*.

## Known limitations

* Synthetic behaviour is a hypothesis about retail, encoded by us; models can partly "rediscover" what we built in.
* ALS is a single-node NumPy implementation (fine to ~10⁶ interactions); larger data needs Spark ALS (see LLD).
* Purchase history inside the served model is a training-time snapshot; production needs an online feature store.
* Best hybrid weights sit at the edge of the tuning grid (popularity 0.45) — extend the grid on real data.
* Online latency ≈170 ms p50 per customer in-process; acceptable for a POC, not optimised.
* Inventory is a current snapshot, so the availability rule is disabled in back-testing to avoid leakage.

## Roadmap after client data discovery

1. Map client tables through `configs/client_template.yaml`; profile; agree DQ thresholds with data owners.
2. Revisit features (sizes, colours, occasion, store/online context), complement definitions and business rules.
3. Re-run the model shortlist on real data with the same protocol; consider sequence-aware or two-tower models
   only if they beat the hybrid.
4. Online feature serving (Lakebase / online tables) for fresh history at request time.
5. Controlled pilot campaign with a hold-out group to measure incremental revenue — the only valid uplift evidence.
6. Production hardening: CI/CD on the bundle, service principals, alerting, scheduled retraining with champion/challenger gates.

## Testing

60 automated tests (unit, integration, smoke, app) pass in the build environment — see `BUILD_STATUS.md` for
the exact command and output.
