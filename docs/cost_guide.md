# Cost guide — exactly when Databricks charges you

Databricks bills **compute while it runs**, measured in DBUs per second. Deploying files, creating jobs,
schemas or a registered model costs nothing by itself. Your contract decides the price per DBU; check it with
your admin or in **Account console → Usage**.

## What is free and what is billed

| Action | Charged? | When it starts / stops |
|---|---|---|
| `databricks bundle validate` | No | — |
| `databricks bundle deploy` (uploads code, creates jobs, schemas, app definition) | No for jobs/schemas · **App: possibly yes** — see "App" below | Check `databricks apps get <name>` right after deploy |
| Creating the catalog / schemas / UC model | No | — |
| **Running a job** (`bundle run rcsi_*_job` or "Run now") | **Yes** — serverless jobs compute | Starts when the run starts, stops when it ends. Smoke config ≈ 1–2 min, demo config ≈ 5–8 min per training run |
| Scheduled jobs | Only if you un-pause them | inference + monitoring schedules ship **PAUSED** |
| Running a notebook on serverless | **Yes** | While cells run; the serverless session ends after it has been idle for a while — detach when done |
| Creating a Git folder, pulling code, creating (not starting) an app | No | — |
| **Databricks App running** | **Yes — every hour it is running, even if nobody opens it** (Medium = 0.5 DBU/h) | Starts on `bundle run rcsi_app` / Start; stops only on **Stop** |
| **SQL warehouse** (the app reads tables through it) | **Yes** — while running (2X-Small = 4 DBU/h) | Starts on first query; stops after its **auto-stop** time — set it to 10 min |
| **Model Serving endpoint** (`rcsi_serving_deploy_job`) | **Yes** — while it has capacity; small fee per wake-up from zero | Scale-to-zero is on: billed while handling traffic and until it scales down after idle; **delete** it when done |
| Delta tables (~60 MB) and MLflow artefacts | Cloud storage only — negligible | Until you drop them |

## Rough budget for this POC (DBUs — multiply by your contract rate)

| Activity | DBUs (approx.) |
|---|---|
| Setup + training + inference + monitoring jobs, smoke config | ~1–3 |
| Same with demo config | ~3–8 |
| App left running for an 8-hour day | ~4 |
| 2X-Small warehouse active 1 hour during the demo | ~4 |
| Serving endpoint used for a 1-hour demo with scale-to-zero | ~1–4 |

These are estimates from run durations measured locally, not measured on Databricks. Measure your actual
usage after the first run:

```sql
SELECT billing_origin_product, sku_name, SUM(usage_quantity) AS dbus
FROM system.billing.usage
WHERE usage_date >= current_date() - INTERVAL 7 DAYS
  AND (custom_tags['project'] = 'retail-cross-sell-intelligence' OR usage_metadata.app_name LIKE 'rcsi%'
       OR usage_metadata.endpoint_name = 'rcsi-cross-sell-recommender')
GROUP BY ALL ORDER BY dbus DESC;
```
(System tables need to be enabled by an admin; otherwise use Account console → Usage.)

## Stop all charges after a demo

```bash
databricks apps stop <app-name> --profile <PROFILE>                              # app compute off
databricks serving-endpoints delete rcsi-cross-sell-recommender --profile <PROFILE>  # if you deployed it
databricks warehouses stop <warehouse-id> --profile <PROFILE>                     # or rely on auto-stop
```
To remove everything the bundle created (jobs, app, schemas *and their tables*):
`databricks bundle destroy -t dev --profile <PROFILE>`.

## Guardrails built into the project
* Schedules ship paused; nothing runs on its own.
* The serving endpoint is a **separate manual job**, never created by training.
* The app does not depend on the endpoint, so you can skip Model Serving entirely (the app's live mode runs the model in-app).
* Scale-to-zero on the endpoint; smallest workload size.
* `dev` target uses the small `smoke_test` volumes.
* Ask your admin for a **budget alert** (Account console → Usage → Budgets).
