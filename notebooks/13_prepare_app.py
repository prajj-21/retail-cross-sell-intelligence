# Databricks notebook source
# MAGIC %md # 13 · Prepare the Databricks App (Git-folder deployments without the CLI)
# MAGIC
# MAGIC A Databricks App only receives its own folder (`app/`). This notebook copies the pipeline package
# MAGIC (`src/rcsi`) and `configs/` into `app/_vendor/` inside this Git folder, and sets the catalog the app reads.
# MAGIC Free: it only copies files. Then create the app in the UI (instructions printed at the end).
# MAGIC
# MAGIC _Independent internal POC — synthetic data only._
# COMMAND ----------

import os, shutil
dbutils.widgets.text("catalog", "db_certification", "Unity Catalog catalog used by the pipeline")
dbutils.widgets.text("schema_prefix", "rcsi_", "Schema prefix used by the pipeline")
CATALOG = dbutils.widgets.get("catalog")
PFX = dbutils.widgets.get("schema_prefix")
ROOT = os.path.abspath("..")
APP = os.path.join(ROOT, "app")
VENDOR = os.path.join(APP, "_vendor")
shutil.rmtree(VENDOR, ignore_errors=True)
shutil.copytree(os.path.join(ROOT, "src", "rcsi"), os.path.join(VENDOR, "rcsi"),
                ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(os.path.join(ROOT, "configs"), os.path.join(VENDOR, "configs"))
print("Vendored into", VENDOR, "->", os.listdir(VENDOR))

# COMMAND ----------

# Point the app at the catalog the pipeline wrote to
path = os.path.join(APP, "app.yaml")
txt = open(path).read()
import re
txt = re.sub(r'(- name: RCSI_CATALOG\n\s+value: )"[^"]*"', rf'\1"{CATALOG}"', txt)
txt = re.sub(r'(- name: RCSI_SCHEMA_PREFIX\n\s+value: )"[^"]*"', rf'\1"{PFX}"', txt)
open(path, "w").write(txt)
print(txt)

# COMMAND ----------

print(f"""Next steps in the UI (creating the app is free; a RUNNING app is billed per hour):
1. Compute -> Apps -> Create app -> Create a custom app. Name: rcsi-<yourname> (lowercase, hyphens, <= 30 chars)
2. App resources -> Add resource -> SQL warehouse -> pick a warehouse -> permission 'Can use'
   -> resource key MUST be:  sql-warehouse
3. Create, then Deploy -> source code path:  {APP}
4. Grant the app's service principal read access (run in SQL editor; principal name is shown on the app page):
   GRANT USE CATALOG ON CATALOG {CATALOG} TO `<app-service-principal>`;   -- may already be granted in a shared catalog
   GRANT USE SCHEMA, SELECT ON SCHEMA {CATALOG}.{PFX}silver TO `<app-service-principal>`;   -- repeat for {PFX}gold, {PFX}ml, {PFX}serving, {PFX}monitoring
   GRANT EXECUTE ON MODEL {CATALOG}.{PFX}ml.cross_sell_recommender TO `<app-service-principal>`;   -- for live in-app inference
5. After the demo: Apps -> your app -> Stop  (stops the hourly charge)""")
