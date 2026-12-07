# Deployment guide

## A. Local (verified)

Requirements: Python ≥ 3.10 (built with 3.13), ~2 GB RAM, Java 17+ only for the optional Spark test.

```bash
cd retail-cross-sell-intelligence
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
export MLFLOW_DISABLE_AGENT_HINT=1

python -m rcsi.pipeline --config smoke_test --job all    # ~20 s
python -m rcsi.pipeline --config demo --job all          # ~3-4 min (100k lines)
python scripts/test_serving.py --config demo             # online serving tests
python scripts/customer_walkthrough.py --config demo     # regenerates docs/customer_walkthrough.md
streamlit run app/app.py                                  # http://localhost:8501 (RCSI_CONFIG=demo by default)
python -m rcsi.serving.api --config demo                 # optional REST service on :8765
# point the app at it:  RCSI_SERVING_URL=http://127.0.0.1:8765/invocations streamlit run app/app.py
mlflow ui --backend-store-uri sqlite:///lakehouse/mlflow.db   # browse experiments and the registry
```

Outputs: `lakehouse/<catalog>/<schema>/<table>.parquet`, MLflow in `lakehouse/mlflow.db` + `lakehouse/mlartifacts`.
Or simply: `bash scripts/run_demo.sh`.

## B. Databricks (implemented, NOT verified in this build — no workspace access)

### Prerequisites
* Unity Catalog-enabled workspace; serverless jobs and serverless SQL warehouse; Model Serving; Databricks Apps.
* Databricks CLI ≥ 0.270 authenticated (`databricks auth login --host <url>`).
* A catalog the deploying identity can use: `retail_cross_sell_demo` (or set `RCSI_CATALOG` / bundle var `catalog`).
  If you lack CREATE CATALOG, ask an admin: `CREATE CATALOG retail_cross_sell_demo;`

### Steps (run in a terminal on your computer, inside the unzipped folder)
Read `docs/cost_guide.md` first: deploying is free, running jobs/app/warehouse/endpoint is billed.
```bash
# 0. once: install CLI (macOS: brew tap databricks/tap && brew install databricks; Windows: winget install Databricks.DatabricksCLI)
databricks auth login --host https://<your-workspace-url> --profile rcsi
# 1. catalog must exist (SQL editor:  CREATE CATALOG IF NOT EXISTS retail_cross_sell_demo;  — or reuse one you own)
databricks warehouses list --profile rcsi          # copy a warehouse ID for the app
# 2. build + upload (free)
bash scripts/package_app.sh                        # Windows: copy src/rcsi and configs into app/_vendor/
databricks bundle validate -t dev --profile rcsi --var="warehouse_id=<ID>" --var="catalog=retail_cross_sell_demo"
databricks bundle deploy   -t dev --profile rcsi --var="warehouse_id=<ID>" --var="catalog=retail_cross_sell_demo"
# 3. run (billed while running)
databricks bundle run rcsi_setup_job     -t dev --profile rcsi --var="warehouse_id=<ID>"
databricks bundle run rcsi_training_job  -t dev --profile rcsi --var="warehouse_id=<ID>"
databricks bundle run rcsi_inference_job -t dev --profile rcsi --var="warehouse_id=<ID>"
databricks bundle run rcsi_monitoring_job -t dev --profile rcsi --var="warehouse_id=<ID>"
databricks bundle run rcsi_app           -t dev --profile rcsi --var="warehouse_id=<ID>"   # app billed per hour from here
# optional, billable: online endpoint
databricks bundle run rcsi_serving_deploy_job -t dev --profile rcsi --var="warehouse_id=<ID>"
# 4. stop charges
databricks apps stop <app-name> --profile rcsi
```
If you use a catalog other than `retail_cross_sell_demo`, also change `RCSI_CATALOG` in `app/app.yaml`.
### Alternative: Git folder, no CLI (recommended if you cannot install tools)
1. Push this repository to GitHub/GitLab/Azure DevOps (private repo). `.gitignore` already excludes data and secrets.
2. Databricks: User settings → Linked accounts → add your Git provider credentials (needed for private repos).
3. Workspace → Create → **Git folder** → paste the repo URL.
4. SQL editor: `CREATE CATALOG IF NOT EXISTS retail_cross_sell_demo;` (or use an existing catalog you own). Set your
   SQL warehouse's auto-stop to 10 minutes.
5. Open `notebooks/99_bootstrap_end_to_end`, attach **Serverless**, set widgets `config = smoke_test`, `schema_prefix = rcsi_` (keeps schemas unique in a shared catalog),
   `catalog = <your catalog>`, **Run all** (billed only while it runs; ~5–10 min incl. package install).
6. Open `notebooks/13_prepare_app`, Run all (free) and follow the printed UI steps to create and deploy the app.
7. Optional, billable: `notebooks/10_model_serving` for the online endpoint — delete it afterwards.
8. To refresh results later, re-run notebooks 09 (batch) / 12 (drift), or create Jobs in the UI that point to the
   notebooks (Jobs & Pipelines → Create job → Notebook task → Serverless).
9. **Stop the app** after each demo. Run `git pull` in the Git folder to get code updates.

### Permissions (least privilege)
```sql
-- pipeline identity (job runner / developer)
GRANT USE CATALOG, CREATE SCHEMA ON CATALOG retail_cross_sell_demo TO `<pipeline-principal>`;
GRANT ALL PRIVILEGES ON SCHEMA retail_cross_sell_demo.landing TO `<pipeline-principal>`;  -- repeat per schema
-- app service principal: read-only on what the app displays
GRANT USE CATALOG ON CATALOG retail_cross_sell_demo TO `<app-sp>`;
GRANT USE SCHEMA, SELECT ON SCHEMA retail_cross_sell_demo.silver TO `<app-sp>`;   -- and gold, ml, serving, monitoring
GRANT EXECUTE ON MODEL retail_cross_sell_demo.ml.cross_sell_recommender TO `<app-sp>`;  -- only for in-app live mode
```
The bundle grants the app `CAN_USE` on the warehouse and `CAN_QUERY` on the serving endpoint.

### Configuration on Databricks
* Jobs pass `--backend databricks` and `--config ${workspace.file_path}/configs/<name>.yaml`.
* MLflow: tracking `databricks`, registry `databricks-uc`, experiment `/Shared/retail-cross-sell-intelligence`.
* App env (`app/app.yaml`): `RCSI_STORAGE_BACKEND=databricks_sql`, warehouse and endpoint injected as resources.

### Compatibility checks to run first (`notebooks/00_environment_setup`)
Python/runtime versions, CREATE SCHEMA in the catalog, MLflow UC registry access, Model Serving availability.

### Fallbacks if a capability is unavailable
| Unavailable | Fallback (preserves the workflow) |
|---|---|
| Unity Catalog registry | `mlflow.set_registry_uri("databricks")` (workspace registry) or local SQLite registry |
| Model Serving | `python -m rcsi.serving.api` on a cluster/VM, or the app's in-app live mode |
| Databricks Apps | run `streamlit run app/app.py` locally with `RCSI_STORAGE_BACKEND=databricks_sql` + `DATABRICKS_WAREHOUSE_ID` |
| Serverless jobs | job clusters (edit `resources/*_job.yml`: `job_cluster_key` + `new_cluster`) |
| CREATE CATALOG | set `RCSI_CATALOG` to an existing catalog |
